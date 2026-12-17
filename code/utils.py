import math
from os.path import join

import numpy as np
import torch
import yaml


def update_config(args, config):
    """Override config attributes with the command-line arguments that were given."""
    for attr in config.__dict__:
        if hasattr(args, attr):
            if getattr(args, attr) is not None:
                setattr(config, attr, getattr(args, attr))
    return config


def save_config(config, path):
    print(config.__dict__)
    with open(join(path, 'config.yml'), 'w') as f:
        yaml.dump(config.__dict__, f, default_flow_style=False)


def adjust_learning_rate(optimizer, epoch, config):
    """Decay the learning rate with half-cycle cosine after warmup"""
    if epoch < config.warmup_epochs:
        lr = config.lr * epoch / config.warmup_epochs
    else:
        lr = config.min_lr + (config.lr - config.min_lr) * 0.5 * \
            (1. + math.cos(math.pi * (epoch - config.warmup_epochs) / (config.num_epoch - config.warmup_epochs)))
    for param_group in optimizer.param_groups:
        if "lr_scale" in param_group:
            param_group["lr"] = lr * param_group["lr_scale"]
        else:
            param_group["lr"] = lr
    return lr


# --------------------------------------------------------
# 1D sine-cosine position embedding
# References: MAE https://github.com/facebookresearch/mae
# --------------------------------------------------------
def get_1d_sincos_pos_embed(embed_dim, length, cls_token=False):
    """
    return:
    pos_embed: [length, embed_dim] or [1+length, embed_dim] (w/ or w/o cls_token)
    """
    grid_l = np.arange(length, dtype=np.float32)
    grid_l = grid_l.reshape([1, length])
    pos_embed = get_1d_sincos_pos_embed_from_grid(embed_dim, grid_l)
    if cls_token:
        pos_embed = np.concatenate([np.zeros([1, embed_dim]), pos_embed], axis=0)
    return pos_embed


def get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
    """
    embed_dim: output dimension for each position
    pos: a list of positions to be encoded: size (M,)
    out: (M, D)
    """
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=float)
    omega /= embed_dim / 2.
    omega = 1. / 10000**omega  # (D/2,)

    pos = pos.reshape(-1)  # (M,)
    out = np.einsum('m,d->md', pos, omega)  # (M, D/2), outer product

    emb_sin = np.sin(out)  # (M, D/2)
    emb_cos = np.cos(out)  # (M, D/2)

    emb = np.concatenate([emb_sin, emb_cos], axis=1)  # (M, D)
    return emb


# --------------------------------------------------------
# Neural-supported visual token selection (Sec. 3.4)
# --------------------------------------------------------
def select_visual_tokens(sim, q):
    """Select the visual tokens supported by the neural response.

    sim: local similarity A of shape [B, N_vox, N_img].
    q:   fraction of all N_vox x N_img (fMRI token, visual token) pairs to keep (top-q).
    Returns a bool mask [B, N_img]. A visual token is selected if it takes part in at least
    one retained pair and has a positive similarity with at least one fMRI token.
    """
    bsize, n_fmri_tokens, n_image_tokens = sim.shape
    k = int(q * n_fmri_tokens * n_image_tokens)

    # top-k (fMRI, visual) pairs of each sample
    _, idx = torch.topk(sim.reshape(bsize, -1), k, dim=1)
    cols = idx % n_image_tokens

    # visual tokens hit by at least one retained pair
    mask_visual = torch.zeros(bsize, n_image_tokens, dtype=torch.bool, device=sim.device)
    batch_indices = torch.arange(bsize, device=sim.device).unsqueeze(1)
    mask_visual[batch_indices, cols] = True

    # keep only visual tokens with a positive similarity to some fMRI token
    mask_visual &= (sim > 0).any(dim=1)
    return mask_visual
