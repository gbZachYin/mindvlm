# --------------------------------------------------------
# Backbone-specific settings
# --------------------------------------------------------

# Offline visual tokens X = E_img(I) of each VLM's frozen image encoder
# (produced by scripts/extract_features.py; paths are relative to <data_path>/stimuli).
#   llava: CLIP ViT-L/14-336, penultimate layer, before the projector. The CLS token
#          (index 0) is dropped, leaving the 24x24 = 576 patch tokens the LLM sees.
#   qwen : Qwen2.5-VL ViT after the 2x2 patch merger (15x15 = 225 tokens per image).
#   gemma: SigLIP after Gemma3's multimodal projector (16x16 = 256 tokens per image).
VISUAL_FEATURES = {
    'llava': dict(path='clip_feature/llava_pre_proj_577_1024_fp32.hdf5', key='feat', dim=1024, n_tokens=576, drop_cls=True),
    'qwen':  dict(path='qwen2_5_feature/qwen_post_merge_225_3k_fp16.hdf5', key='feat', dim=3584, n_tokens=225, drop_cls=False),
    'gemma': dict(path='gemma_feature/siglip_post_proj_256_2560_fp16.hdf5', key='feat', dim=2560, n_tokens=256, drop_cls=False),
}

# Dimension d of the shared neural-visual space for each backbone
PROJ_DIM = {'llava': 512, 'qwen': 768, 'gemma': 768}

# Frozen VLMs and generation settings used for the reported captions.
#   llava: stage-1 checkpoint of LLaVA-1.5-7B (frozen Vicuna-7B-v1.5 + stage-1 projector), not the
#          instruction-tuned release; built by scripts/assemble_llava.py (requires transformers==4.44.2)
#   qwen / gemma: loaded from the Hugging Face Hub (require transformers==5.3.0)
CAPTIONERS = {
    'llava': dict(ckpt='./saved_ckpt/llava_s1',
                  prompt='Please describe the image as simply as possible.',
                  max_new_tokens=32),
    'qwen':  dict(ckpt='Qwen/Qwen2.5-VL-7B-Instruct',
                  prompt='Describe this image.',
                  max_new_tokens=16),
    'gemma': dict(ckpt='google/gemma-3-4b-it',
                  prompt='Describe this image as simple as possible.  Do not add any introduction or extra words.',
                  max_new_tokens=16),
}


class Config_MindVLM():
    """Stage 1: neural-visual alignment (code/main.py)."""
    def __init__(self):
        # Project setting
        self.project = 'mindvlm'
        self.data_path = './nsd'
        self.output_path = './results'
        self.vlm = 'llava'          # llava | qwen | gemma
        self.subj = 1               # one encoder per subject: 1, 2, 5, 7
        self.beta_type = 'avg'      # fMRI betas averaged over the 3 repetitions of each image
        self.num_workers = 16
        self.seed = 2025
        self.use_wandb = False

        # fMRI encoder E_vox
        self.patch_size = 64
        self.fmri_dim = 768
        self.depth = 4
        self.num_heads = 4
        self.mlp_ratio = 1.0
        self.drop_rate = 0.4        # dropout, attention dropout and drop path
        # Shared space
        self.proj_dim = None        # None -> PROJ_DIM[vlm]
        self.logit_scale_init = 2.6592

        # Training
        self.lr = 7.5e-4
        self.min_lr = 1e-6
        self.weight_decay = 0.05
        self.num_epoch = 150
        self.warmup_epochs = 10
        self.batch_size = 1000
        self.eval_batch_size = 1000  # contrastive loss/accuracy on the 1000 test pairs at once
        self.clip_grad = 0.8
        self.accum_iter = 1
        self.ckpt_hist = 5
        self.save_metric = 'all'     # test loss, used to pick model_best.pth.tar (the paper uses last.pth.tar)

        # distributed training
        self.local_rank = 0


class Config_Eval():
    """Stage 2 (token selection), stage 3 (neural-grounded captioning) and evaluation (code/eval.py)."""
    def __init__(self):
        # Project setting
        self.data_path = './nsd'
        self.output_path = './results'
        self.vlm = 'llava'          # llava | qwen | gemma
        self.subj = 1               # one subject per run: 1, 2, 5, 7 (the paper reports their mean)
        self.ckpt = None            # trained encoder of the subject (None -> ./saved_ckpt/<vlm>/subj0X/last.pth.tar)
        self.beta_type = 'avg'
        self.num_workers = 8
        self.seed = 2025

        # Token selection
        self.apply_mask = True      # False -> the base VLM on the full image ('Original' rows of Table 1)
        self.top_q = 0.7            # fraction of (fMRI, visual) token pairs kept
        self.mask_mode = 'prefill'  # 'prefill' (as in the paper) or 'all' (see README)

        # Captioning
        self.vlm_ckpt = None        # None -> CAPTIONERS[vlm]['ckpt']
        self.batch_size = 40
        self.max_samples = None     # caption only the first N test images (quick tests)

        # Evaluation
        self.splits = ['whole']     # whole test set, and test images without / with semantic loss: 'noloss', 'loss'
