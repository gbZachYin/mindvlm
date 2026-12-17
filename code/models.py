from dataclasses import dataclass

import torch
import torch.nn as nn
from timm.models.vision_transformer import Block

from utils import get_1d_sincos_pos_embed


class PatchEmbed1D(nn.Module):
    """ 1 Dimensional version of data (fmri voxels) to Patch Embedding
    """
    def __init__(self, n_voxels=224, patch_size=16, in_chans=1, embed_dim=768):
        super().__init__()
        self.num_patches = n_voxels // patch_size
        self.proj = nn.Conv1d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x, **kwargs):
        x = self.proj(x).transpose(1, 2).contiguous()  # put embed_dim at the last dimension
        return x


class FMRITransformer(nn.Module):
    """ViT over 1D voxel patches: padded voxels [B, 1, L] -> neural tokens [B, N_vox, D]."""
    def __init__(self, n_voxels, patch_size=64, embed_dim=768, depth=4, num_heads=4, mlp_ratio=1.0, drop_rate=0.4):
        super().__init__()
        self.patch_embed = PatchEmbed1D(n_voxels, patch_size, 1, embed_dim)
        self.num_patches = self.patch_embed.num_patches
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, embed_dim), requires_grad=False)  # fixed sin-cos embedding

        self.blocks = nn.ModuleList([
            Block(embed_dim, num_heads, mlp_ratio, qkv_bias=True, norm_layer=nn.LayerNorm,
                  attn_drop=drop_rate, drop=drop_rate, drop_path=drop_rate)
            for _ in range(depth)])

        self.initialize_weights()

    def initialize_weights(self):
        # initialize (and freeze) pos_embed by sin-cos embedding
        pos_embed = get_1d_sincos_pos_embed(self.pos_embed.shape[-1], self.num_patches, cls_token=False)
        self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))

        # initialize patch_embed like nn.Linear (instead of nn.Conv2d)
        w = self.patch_embed.proj.weight.data
        torch.nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
        # initialize nn.Linear, nn.LayerNorm and nn.Conv1d
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            # we use xavier_uniform following official JAX ViT:
            torch.nn.init.xavier_uniform_(m.weight)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv1d):
            torch.nn.init.normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        if x.ndim == 2:
            x = torch.unsqueeze(x, dim=0)
        # embed patches and add pos embed
        x = self.patch_embed(x)
        x += self.pos_embed
        # apply Transformer blocks
        for blk in self.blocks:
            x = blk(x)
        return x


class FMRIEncoder(nn.Module):
    """E_vox in the paper (Eq. 3): voxels -> neural tokens F of shape [B, N_vox, D_vox]."""
    def __init__(self, **kwargs):
        super().__init__()
        self.encoder = FMRITransformer(**kwargs)

    def forward(self, voxels):
        return self.encoder(voxels)


def _get_vector_norm(tensor: torch.Tensor) -> torch.Tensor:
    """Equivalent to tensor.norm(p=2, dim=-1, keepdim=True)."""
    square_tensor = torch.pow(tensor, 2)
    sum_tensor = torch.sum(square_tensor, dim=-1, keepdim=True)
    normed_tensor = torch.pow(sum_tensor, 0.5)
    return normed_tensor


@dataclass
class MindVLMOutput:
    logits_per_fmri: torch.Tensor = None   # [B_fmri, B_img], cosine similarity scaled by the learned temperature
    logits_per_image: torch.Tensor = None  # [B_img, B_fmri]
    fmri_embeds: torch.Tensor = None       # z_vox, [B, d]
    image_embeds: torch.Tensor = None      # z_img, [B, d]


class MindVLM(nn.Module):
    """Neural-visual alignment (Sec. 3.3) and local neural-visual similarity (Sec. 3.4).

    voxel_model : fMRI encoder E_vox (trainable)
    voxel_proj  : W_vox, projects neural tokens into the shared space
    vision_proj : W_img, projects the (frozen, precomputed) visual tokens into the shared space
    logit_scale : log(1/tau), learnable temperature of the contrastive loss
    """
    def __init__(self, n_voxels, visual_dim, proj_dim=512, patch_size=64, fmri_dim=768, depth=4,
                 num_heads=4, mlp_ratio=1.0, drop_rate=0.4, logit_scale_init=2.6592):
        super().__init__()
        self.n_voxels = n_voxels
        self.patch_size = patch_size
        self.voxel_model = FMRIEncoder(n_voxels=n_voxels, patch_size=patch_size, embed_dim=fmri_dim, depth=depth,
                                       num_heads=num_heads, mlp_ratio=mlp_ratio, drop_rate=drop_rate)
        self.voxel_proj = nn.Linear(fmri_dim, proj_dim, bias=False)
        self.vision_proj = nn.Linear(visual_dim, proj_dim, bias=False)
        self.logit_scale = nn.Parameter(torch.tensor(logit_scale_init))

    def forward(self, voxels, img_feats, *args, **kwargs):
        """Global alignment: average-pool tokens (Eq. 4), project (Eq. 5) and compare (Eq. 6)."""
        image_embeds = self.vision_proj(img_feats.mean(1))
        fmri_embeds = self.voxel_proj(self.voxel_model(voxels).mean(1))

        # normalized features
        image_embeds = image_embeds / _get_vector_norm(image_embeds)
        fmri_embeds = fmri_embeds / _get_vector_norm(fmri_embeds)

        # cosine similarity as logits
        logits_per_fmri = torch.matmul(fmri_embeds, image_embeds.t())
        logits_per_fmri = logits_per_fmri * self.logit_scale.exp()

        return MindVLMOutput(
            logits_per_fmri=logits_per_fmri,
            logits_per_image=logits_per_fmri.t(),
            fmri_embeds=fmri_embeds,
            image_embeds=image_embeds,
        )

    def calculate_local_similarity(self, voxels, img_feats, *args, **kwargs):
        """Local similarity A = Z_vox Z_img^T (Eq. 8-9) between L2-normalised projected tokens: [B, N_vox, N_img]."""
        image_embeds = self.vision_proj(img_feats)
        fmri_embeds = self.voxel_proj(self.voxel_model(voxels))

        # normalized features
        image_embeds = image_embeds / _get_vector_norm(image_embeds)
        fmri_embeds = fmri_embeds / _get_vector_norm(fmri_embeds)

        return torch.einsum('bnd,bmd->bnm', fmri_embeds, image_embeds)

    @classmethod
    def from_checkpoint(cls, ckpt_path, map_location='cpu', **kwargs):
        """Build a model whose sizes are read from the checkpoint, then load its weights.

        Accepts the full training checkpoint (results/.../last.pth.tar) or a bare state_dict.
        Architecture hyper-parameters that are not stored in the weights (number of heads,
        dropout) can be overridden with kwargs; the defaults match the released models.
        """
        ckpt = torch.load(ckpt_path, map_location=map_location, weights_only=False)
        state_dict = ckpt.get('state_dict', ckpt)
        state_dict = {k[len('module.'):] if k.startswith('module.') else k: v for k, v in state_dict.items()}

        n_tokens, fmri_dim = state_dict['voxel_model.encoder.pos_embed'].shape[1:]
        patch_size = state_dict['voxel_model.encoder.patch_embed.proj.weight'].shape[-1]
        proj_dim, visual_dim = state_dict['vision_proj.weight'].shape
        depth = len({k.split('.')[3] for k in state_dict if k.startswith('voxel_model.encoder.blocks.')})
        mlp_ratio = state_dict['voxel_model.encoder.blocks.0.mlp.fc1.weight'].shape[0] / fmri_dim

        model = cls(n_voxels=n_tokens * patch_size, visual_dim=visual_dim, proj_dim=proj_dim, patch_size=patch_size,
                    fmri_dim=fmri_dim, depth=depth, mlp_ratio=mlp_ratio, **kwargs)
        model.load_state_dict(state_dict, strict=True)
        return model
