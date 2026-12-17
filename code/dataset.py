from math import ceil
from os import path

import h5py
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from config import VISUAL_FEATURES

# NSD stimuli: the official nsd_stimuli.hdf5 ('imgBrick', 73000x425x425x3 uint8) or the same
# array saved as a torch tensor (loaded memory-mapped).
STIMULI_FILES = ('nsd_stimuli.hdf5', '73k_425_uint8.pt')


def wrap_padding(x, length):
    assert x.ndim == 1
    return np.pad(x, (0, length - x.shape[-1]), 'wrap').reshape(1, -1)


def load_meta(root, beta_type='avg', train=False):
    """List of (subject, fmri_index, nsd_id) tuples. Accepts '<split>_meta.pt' or 'betas_<split>_meta.pt'."""
    split = 'train' if train else 'test'
    fmri_root = path.join(root, 'fmri', beta_type)
    for name in (f'{split}_meta.pt', f'betas_{split}_meta.pt'):
        if path.exists(path.join(fmri_root, name)):
            return torch.load(path.join(fmri_root, name), weights_only=False)
    raise FileNotFoundError(f'No {split}_meta.pt or betas_{split}_meta.pt in {fmri_root}')


def open_stimuli(root):
    """Indexable array of the 73k NSD stimuli: stimuli[nsd_id] -> uint8 [425, 425, 3]."""
    for name in STIMULI_FILES:
        f = path.join(root, 'stimuli', name)
        if path.exists(f):
            if f.endswith('.hdf5'):
                return h5py.File(f, 'r')['imgBrick']
            return torch.load(f, mmap=True, weights_only=True)
    raise FileNotFoundError(f'None of {STIMULI_FILES} found in {path.join(root, "stimuli")}')


class NSDDataset(Dataset):
    """fMRI responses of one subject paired with the offline visual tokens of the stimulus (stages 1 and 2)."""
    def __init__(self, root='./nsd', subj=1, vlm='llava', train=True, beta_type='avg', patch_size=64):
        # fmri data
        self.fmri_path = path.join(root, 'fmri', beta_type, f'subj{subj:02d}_fp32_renorm.hdf5')
        self.meta = [x for x in load_meta(root, beta_type, train) if x[0] == subj]
        self.nsd_ids = [int(x[2]) for x in self.meta]
        with h5py.File(self.fmri_path, 'r') as f:
            n_raw_voxels = f['betas'].shape[-1]
        self.n_voxels = patch_size * ceil(n_raw_voxels / patch_size)

        # image data: visual tokens of the VLM's frozen image encoder
        spec = VISUAL_FEATURES[vlm]
        self.feat_path = path.join(root, 'stimuli', spec['path'])
        self.feat_key = spec['key']
        self.drop_cls = spec['drop_cls']

        # HDF5 files are opened lazily, once per DataLoader worker
        self.fmri_file = None
        self.image_feature_file = None

    def __len__(self):
        return len(self.meta)

    def __getitem__(self, idx):
        if self.fmri_file is None:
            self.fmri_file = h5py.File(self.fmri_path, 'r')['betas']
            self.image_feature_file = h5py.File(self.feat_path, 'r')[self.feat_key]

        _, fmri_idx, img_idx = self.meta[idx]
        voxel_padded = wrap_padding(self.fmri_file[fmri_idx], self.n_voxels)
        img_feats = self.image_feature_file[img_idx, 1:] if self.drop_cls else self.image_feature_file[img_idx]

        return {
            'voxels': voxel_padded,
            'img_feats': img_feats,
        }


def nsdcap_collate(batch):
    out = {
        'nsd_ids': [s['nsd_id'] for s in batch],
        'images': torch.stack([s['image'] for s in batch], dim=0),
        'captions': [s['captions'] for s in batch],
        'visual_masks': torch.stack([s['visual_mask'] for s in batch], dim=0) if 'visual_mask' in batch[0] else None,
    }
    return out


class NSDCaptionDataset(Dataset):
    """The 1000 shared test stimuli (in the order of one subject's test set) with their MS-COCO captions (stage 3)."""
    def __init__(self, root='./nsd', subj=1, beta_type='avg', visual_masks=None):
        self.root = root
        self.nsd_ids = [int(x[2]) for x in load_meta(root, beta_type, train=False) if x[0] == subj]

        # mapping from nsd id to coco id, and coco id to its MS-COCO captions
        stim_info = pd.read_csv(path.join(root, 'fmri', 'nsd_stim_info_merged.csv'))
        self.nsd_to_coco = dict(zip(stim_info['nsdId'], stim_info['cocoId']))
        self.caption_file = torch.load(path.join(root, 'stimuli', 'coco_caption.pt'), weights_only=False)

        if visual_masks is not None:
            assert len(visual_masks) == len(self.nsd_ids), 'one visual mask per test image is expected'
        self.visual_masks = visual_masks
        self.image_file = None  # opened lazily, once per DataLoader worker

    def __len__(self):
        return len(self.nsd_ids)

    def __getitem__(self, idx):
        if self.image_file is None:
            self.image_file = open_stimuli(self.root)

        nsd_id = self.nsd_ids[idx]
        image = self.image_file[nsd_id]  # uint8 [425, 425, 3]
        sample = {
            'nsd_id': nsd_id,
            'image': image.clone() if isinstance(image, torch.Tensor) else torch.from_numpy(image),
            'captions': self.caption_file[self.nsd_to_coco[nsd_id]],
        }
        if self.visual_masks is not None:
            sample['visual_mask'] = self.visual_masks[idx]
        return sample
