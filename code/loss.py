import torch
import torch.nn as nn


def contrastive_loss(logits: torch.Tensor) -> torch.Tensor:
    """Eq. (6): InfoNCE where the i-th query matches the i-th target of the batch."""
    return nn.functional.cross_entropy(logits, torch.arange(len(logits), device=logits.device))


def clip_loss(similarity: torch.Tensor) -> dict:
    """Eq. (7): symmetric CLIP-style loss on the [B_fmri, B_img] logits."""
    fmri_loss = contrastive_loss(similarity)        # L_vox->img
    image_loss = contrastive_loss(similarity.t())   # L_img->vox
    return {
        'fmri': fmri_loss,
        'image': image_loss,
        'all': (fmri_loss + image_loss) / 2.0
    }
