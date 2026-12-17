"""Neural-grounded captioning and its evaluation for one subject (Sec. 3.4; Tables 1 and 3, Appendix A.6).

The trained MindVLM encoder of the subject computes the local similarity A = Z_vox Z_img^T between the neural
tokens and the visual tokens of each test image (stage 2, Eq. 8-9), and the visual tokens in the top-q
(fMRI token, visual token) pairs are selected. A frozen VLM then describes the unaltered test image with the
unselected visual tokens hidden from its language model (stage 3, see --mask_mode).

The captions are scored against the MS-COCO references on the whole test set ('whole') and on the test images
without / with semantic loss ('noloss' / 'loss'), i.e. whether NSD's crop removed more than 50% of the pixels of
at least one COCO object (column 'loss' of nsd_stim_info_merged.csv). The paper reports the mean over subj01,
subj02, subj05 and subj07.

    # MindVLM (Table 1 uses q=0.7)
    python code/eval.py --vlm llava --subj 1 --top_q 0.7
    # the base VLM on the full image ('Original' rows of Table 1)
    python code/eval.py --vlm llava --no_mask
    # Table 3 (q=0.35), and MindVLM* on the test images without semantic loss (Appendix A.6)
    python code/eval.py --vlm llava --subj 1 --top_q 0.35 --splits whole noloss
"""
import os
import json
import time
import argparse
import datetime

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from config import Config_Eval, CAPTIONERS
from dataset import NSDDataset, NSDCaptionDataset, nsdcap_collate
from metrics import caption_metrics, format_metrics
from models import MindVLM
from utils import update_config, select_visual_tokens
from vlms import build_captioner


def get_args_parser():
    parser = argparse.ArgumentParser('MindVLM captioning and evaluation')
    parser.add_argument('--vlm', type=str, choices=list(CAPTIONERS))
    parser.add_argument('--subj', type=int, choices=[1, 2, 5, 7])
    parser.add_argument('--ckpt', type=str,
                        help='trained encoder of the subject (default: ./saved_ckpt/<vlm>/subj0X/last.pth.tar)')
    parser.add_argument('--top_q', type=float)
    parser.add_argument('--no_mask', dest='apply_mask', action='store_false', default=None,
                        help='caption the full images with the base VLM')
    parser.add_argument('--mask_mode', type=str, choices=['prefill', 'all'])
    parser.add_argument('--splits', type=str, nargs='+', choices=['whole', 'noloss', 'loss'])
    parser.add_argument('--vlm_ckpt', type=str)
    parser.add_argument('--data_path', type=str)
    parser.add_argument('--output_path', type=str)
    parser.add_argument('--batch_size', type=int)
    parser.add_argument('--num_workers', type=int)
    parser.add_argument('--max_samples', type=int)
    return parser


@torch.no_grad()
def select_tokens(config, ckpt, device):
    """Stage 2: local similarity A of every test pair and top-q selection -> bool masks [N_test, N_img]."""
    model = MindVLM.from_checkpoint(ckpt).to(device).eval()
    test_set = NSDDataset(root=config.data_path, subj=config.subj, vlm=config.vlm, train=False,
                          beta_type=config.beta_type, patch_size=model.patch_size)
    assert test_set.n_voxels == model.n_voxels, \
        f'{ckpt} expects {model.n_voxels} voxels but subj{config.subj:02d} has {test_set.n_voxels}: wrong subject?'

    # all test pairs in one batch, as for the paper
    loader = DataLoader(test_set, batch_size=len(test_set), shuffle=False, num_workers=config.num_workers)
    sim = torch.cat([model.calculate_local_similarity(data['voxels'].to(device), data['img_feats'].to(device).float())
                     for data in loader])  # [N_test, N_vox, N_img]
    return select_visual_tokens(sim, config.top_q).cpu()


@torch.no_grad()
def caption_test_set(captioner, config, visual_masks=None):
    """Stage 3: captions of the test images, in the order of the subject's test set, and their MS-COCO references."""
    test_set = NSDCaptionDataset(root=config.data_path, subj=config.subj, beta_type=config.beta_type,
                                 visual_masks=visual_masks)
    if config.max_samples:
        test_set = Subset(test_set, range(config.max_samples))
    loader = DataLoader(test_set, batch_size=config.batch_size, shuffle=False, pin_memory=True,
                        num_workers=config.num_workers, collate_fn=nsdcap_collate)

    nsd_ids, preds, refs = [], [], []
    for data in tqdm(loader):
        preds += captioner.generate(data['images'], data['visual_masks'])
        nsd_ids += data['nsd_ids']
        refs += data['captions']
    return nsd_ids, preds, refs


def evaluate(preds, refs, nsd_ids, config):
    """Corpus metrics on the whole test set and on the test images without / with semantic loss."""
    stim_info = pd.read_csv(os.path.join(config.data_path, 'fmri', 'nsd_stim_info_merged.csv'))
    loss = dict(zip(stim_info['nsdId'], stim_info['loss']))
    has_loss = np.array([loss[i] > 0 for i in nsd_ids])
    indices = {'whole': np.arange(len(nsd_ids)), 'noloss': np.where(~has_loss)[0], 'loss': np.where(has_loss)[0]}

    metrics = {}
    for split in config.splits:
        idx = indices[split]
        metrics[split] = {'n_images': len(idx),
                          **caption_metrics([preds[i] for i in idx], [refs[i] for i in idx])}
    return metrics


def main(config):
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    spec = CAPTIONERS[config.vlm]

    # Stage 2: visual tokens supported by the subject's brain activity
    visual_masks = None
    if config.apply_mask:
        ckpt = config.ckpt or os.path.join('./saved_ckpt', config.vlm, f'subj{config.subj:02d}', 'last.pth.tar')
        print(f'Selecting the visual tokens of subj{config.subj:02d} with {ckpt}')
        visual_masks = select_tokens(config, ckpt, device)
        torch.cuda.empty_cache()

    # Stage 3: captioning with the frozen VLM
    captioner = build_captioner(config.vlm, config.vlm_ckpt or spec['ckpt'], device, mask_mode=config.mask_mode,
                                prompt=spec['prompt'], max_new_tokens=spec['max_new_tokens'])
    start_time = time.time()
    print('Start captioning ... ...')
    nsd_ids, preds, refs = caption_test_set(captioner, config, visual_masks)
    print('Captioning time {}'.format(str(datetime.timedelta(seconds=int(time.time() - start_time)))))

    # Evaluation against the MS-COCO references (x100 as in the paper)
    metrics = evaluate(preds, refs, nsd_ids, config)
    for split, m in metrics.items():
        print(f'[{split}, {m["n_images"]} images] {format_metrics(m)}')

    if config.apply_mask:
        name = f'subj{config.subj:02d}_q{config.top_q}' + ('' if config.mask_mode == 'prefill' else f'_{config.mask_mode}')
    else:
        name = 'base'  # the full images are the same 1000 test images for every subject
    out_file = os.path.join(config.output_path, config.vlm, 'captions', name + '.json')
    os.makedirs(os.path.dirname(out_file), exist_ok=True)
    with open(out_file, 'w') as f:
        json.dump({
            'vlm': config.vlm,
            'subj': config.subj if config.apply_mask else None,
            'top_q': config.top_q if config.apply_mask else None,
            'mask_mode': config.mask_mode if config.apply_mask else None,
            'nsd_ids': nsd_ids,
            'captions': preds,
            'metrics': metrics,
        }, f, indent=1)
    print(f'Saved captions and metrics to {out_file}')


if __name__ == '__main__':
    args = get_args_parser().parse_args()
    main(update_config(args, Config_Eval()))
