"""Stage 1: neural-visual alignment (Sec. 3.3).

Trains one fMRI encoder per (subject, VLM) by aligning average-pooled neural tokens with the
average-pooled visual tokens of the frozen VLM image encoder (symmetric CLIP loss, no text, no LLM).

    python code/main.py --vlm llava --subj 1
"""
import os
import time
import argparse
import datetime

import numpy as np
from tqdm import tqdm

import torch
from torch.utils.data import DataLoader
from torch.nn.parallel import DistributedDataParallel

import timm.optim.optim_factory as optim_factory
from timm.utils import CheckpointSaver

from config import Config_MindVLM, VISUAL_FEATURES, PROJ_DIM
from dataset import NSDDataset
from loss import clip_loss
from metrics import clip_accuracy
from models import MindVLM
from trainer import NativeScalerWithGradNormCount as NativeScaler
from utils import save_config, adjust_learning_rate, update_config


class wandb_logger:
    def __init__(self, config):
        import wandb
        self.wandb = wandb
        wandb.init(
            project=config.project,
            anonymous="allow",
            group=config.vlm,
            name=f'{config.vlm}_subj{config.subj:02d}',
            config=config.__dict__,
            reinit=True)
        self.step = None

    def log(self, name, data, step=None):
        if step is None:
            self.wandb.log({name: data})
        else:
            self.wandb.log({name: data}, step=step)
            self.step = step

    def watch_model(self, *args, **kwargs):
        self.wandb.watch(*args, **kwargs)

    def finish(self):
        self.wandb.finish(quiet=True)


def get_args_parser():
    parser = argparse.ArgumentParser('MindVLM neural-visual alignment')

    # Project setting
    parser.add_argument('--vlm', type=str, choices=list(VISUAL_FEATURES))
    parser.add_argument('--subj', type=int)
    parser.add_argument('--data_path', type=str)
    parser.add_argument('--output_path', type=str)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--use_wandb', action='store_true', default=None)

    # Model parameters
    parser.add_argument('--depth', type=int)
    parser.add_argument('--num_heads', type=int)
    parser.add_argument('--proj_dim', type=int)

    # Training parameters
    parser.add_argument('--lr', type=float)
    parser.add_argument('--num_epoch', type=int)
    parser.add_argument('--batch_size', type=int)

    # distributed training parameters
    parser.add_argument('--local-rank', '--local_rank', dest='local_rank', type=int)

    return parser


def train_one_epoch(_model, _loader, _optimizer, _device, _epoch, _loss_fn,
                    _eval_fn, _loss_scaler, _config=None):

    _model.train()
    _loss_res = {'fmri': 0.0, 'image': 0.0, 'all': 0.0}
    _eval_res = {'fmri': 0, 'image': 0, 'n_samples': 0}
    accum_iter = _config.accum_iter

    for _bid, _data in enumerate(tqdm(_loader, disable=_config.local_rank != 0)):
        # we use a per iteration (instead of per epoch) lr scheduler
        if _bid % accum_iter == 0:
            adjust_learning_rate(_optimizer, _bid / len(_loader) + _epoch, _config)

        _data = {k: d.to(_device) for k, d in _data.items()}

        with torch.amp.autocast('cuda'):
            _out = _model(**_data)

        _loss_dict = _loss_fn(_out.logits_per_fmri)
        _loss = _loss_dict['all']
        _optimizer.zero_grad()

        if _loss.isnan() or _loss.isinf():
            raise ValueError(f"Loss is {_loss.item()}, stopping training at step {_bid} epoch {_epoch}")

        _loss_scaler(_loss, _optimizer, parameters=_model.parameters(), clip_grad=_config.clip_grad)

        for _k in _loss_res.keys(): _loss_res[_k] += _loss_dict[_k].item() / len(_loader)
        _eval_dict = _eval_fn(_out.logits_per_fmri)
        for _k in _eval_res.keys(): _eval_res[_k] += _eval_dict[_k]

    return _loss_res, _eval_res


@torch.no_grad()
def evaluate(_model, _loader, _loss_fn, _eval_fn, _device, _epoch):

    _model.eval()
    _loss_res = {'fmri': 0.0, 'image': 0.0, 'all': 0.0}
    _eval_res = {'fmri': 0, 'image': 0, 'n_samples': 0}

    for _bid, _data in enumerate(_loader):

        _data = {k: d.to(_device) for k, d in _data.items()}

        with torch.amp.autocast('cuda'):
            _out = _model(**_data)

        _loss_dict = _loss_fn(_out.logits_per_fmri)
        _loss = _loss_dict['all']

        if _loss.isnan() or _loss.isinf():
            raise ValueError(f"Loss is {_loss.item()}, stopping testset evaluating at step {_bid} epoch {_epoch}")

        for _k in _loss_res.keys(): _loss_res[_k] += _loss_dict[_k].item() / len(_loader)
        _eval_dict = _eval_fn(_out.logits_per_fmri)
        for _k in _eval_res.keys(): _eval_res[_k] += _eval_dict[_k]

    return _loss_res, _eval_res


def log_epoch(_logger, _split, _loss_res, _eval_res, _epoch):
    _acc = {k: _eval_res[k] / _eval_res['n_samples'] for k in ('fmri', 'image')}
    print(f'[epoch {_epoch:03d}] {_split}: loss {_loss_res["all"]:.4f} | '
          f'fmri->image acc {_acc["fmri"]:.4f} | image->fmri acc {_acc["image"]:.4f}')
    if _logger is not None:
        for _n, _v in _loss_res.items(): _logger.log(f'{_split}_{_n}_loss', _v, step=_epoch)
        for _k, _v in _acc.items(): _logger.log(f'{_split}_{_k}_acc', _v, step=_epoch)


def main(config):

    distributed = int(os.environ.get('WORLD_SIZE', 1)) > 1
    if distributed:
        config.local_rank = int(os.environ.get('LOCAL_RANK', config.local_rank))
        torch.cuda.set_device(config.local_rank)
        torch.distributed.init_process_group(backend='nccl')

    config.proj_dim = config.proj_dim or PROJ_DIM[config.vlm]
    output_path = os.path.join(config.output_path, config.vlm, f'subj{config.subj:02d}',
                               datetime.datetime.now().strftime("%Y-%m-%d-%H-%M-%S"))
    config.output_path = output_path

    device = torch.device(f'cuda:{config.local_rank}') if torch.cuda.is_available() else torch.device('cpu')
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)

    # create dataset and dataloader
    train_set = NSDDataset(root=config.data_path, subj=config.subj, vlm=config.vlm, train=True,
                           beta_type=config.beta_type, patch_size=config.patch_size)
    test_set = NSDDataset(root=config.data_path, subj=config.subj, vlm=config.vlm, train=False,
                          beta_type=config.beta_type, patch_size=config.patch_size)
    config.n_voxels = train_set.n_voxels
    is_main = config.local_rank == 0  # only the main process prints, logs and saves
    if is_main:
        print(f'Dataset size: {len(train_set)} train / {len(test_set)} test\nNumber of voxels: {train_set.n_voxels}')

    logger = wandb_logger(config) if (config.use_wandb and config.local_rank == 0) else None
    if config.local_rank == 0:
        os.makedirs(output_path, exist_ok=True)
        save_config(config, output_path)

    sampler = torch.utils.data.DistributedSampler(train_set, rank=config.local_rank) if distributed else None
    train_loader = DataLoader(train_set, batch_size=config.batch_size, sampler=sampler,
                              shuffle=(sampler is None), pin_memory=True, num_workers=config.num_workers)
    test_loader = DataLoader(test_set, batch_size=config.eval_batch_size, shuffle=False,
                             pin_memory=True, num_workers=config.num_workers)

    # create model
    model = MindVLM(n_voxels=train_set.n_voxels,
                    visual_dim=VISUAL_FEATURES[config.vlm]['dim'],
                    proj_dim=config.proj_dim,
                    patch_size=config.patch_size,
                    fmri_dim=config.fmri_dim,
                    depth=config.depth,
                    num_heads=config.num_heads,
                    mlp_ratio=config.mlp_ratio,
                    drop_rate=config.drop_rate,
                    logit_scale_init=config.logit_scale_init)
    model.to(device)
    if distributed:
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
        model = DistributedDataParallel(model, device_ids=[config.local_rank], output_device=config.local_rank, find_unused_parameters=False)

    param_groups = optim_factory.add_weight_decay(model, config.weight_decay)
    optimizer = torch.optim.AdamW(param_groups, lr=config.lr, betas=(0.9, 0.95))
    if is_main:
        print(optimizer)
    loss_scaler = NativeScaler()

    if logger is not None:
        logger.watch_model(model, log='all', log_freq=1000)

    saver = None
    best_metric = best_epoch = None
    if config.local_rank == 0:
        saver = CheckpointSaver(
            model=model, optimizer=optimizer, amp_scaler=loss_scaler,
            checkpoint_dir=output_path, recovery_dir=output_path,
            decreasing=config.save_metric == 'all', max_history=config.ckpt_hist)

    start_time = time.time()
    if is_main:
        print('Start training MindVLM ... ...')

    for ep in range(config.num_epoch):
        if distributed:
            sampler.set_epoch(ep)  # to shuffle the data at every epoch
        train_loss, train_eval = train_one_epoch(model, train_loader, optimizer, device, ep, clip_loss,
                                                 clip_accuracy, loss_scaler, config)
        test_loss, test_eval = evaluate(model, test_loader, clip_loss, clip_accuracy, device, ep)

        if config.local_rank == 0:
            log_epoch(logger, 'train', train_loss, train_eval, ep)
            log_epoch(logger, 'test', test_loss, test_eval, ep)
            if logger is not None:
                logger.log('lr', optimizer.param_groups[0]['lr'], step=ep)
                logger.log('time (min)', (time.time() - start_time) / 60.0, step=ep)

        if saver is not None:
            # last.pth.tar is updated every epoch; model_best.pth.tar follows the test loss
            metric = test_loss[config.save_metric] if config.save_metric in test_loss else test_eval[config.save_metric]
            best_metric, best_epoch = saver.save_checkpoint(ep, metric=metric)

    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    if is_main:
        print('Training time {}'.format(total_time_str))
        print(f'Checkpoints saved to {output_path} (last.pth.tar is the one used in the paper)')

    if logger is not None and best_metric is not None:
        logger.log('Best metric:', best_metric, step=config.num_epoch - 1)
        logger.log('Best epoch:', best_epoch, step=config.num_epoch - 1)
        logger.finish()


if __name__ == '__main__':
    os.environ["WANDB_START_METHOD"] = "thread"
    os.environ['WANDB_DIR'] = "."

    args = get_args_parser()
    args = args.parse_args()
    config = Config_MindVLM()
    config = update_config(args, config)
    main(config)
