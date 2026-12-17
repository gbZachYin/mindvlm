# MindVLM: Neural-Grounded Visual Captioning via Subject-Aware Semantic Evidence Selection (NeurIPS 2026)

[![Paper](https://img.shields.io/badge/arXiv-Paper-red)](https://arxiv.org/abs/2610.12673)
[![Website](https://img.shields.io/badge/Project-Website-blue)](https://zachyin.com/mindvlm/)
[![OpenReview](https://img.shields.io/badge/OpenReview-Forum-8c1b13)](https://openreview.net/forum?id=D1By8Wvrqy)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Data-yellow)](https://huggingface.co/datasets/zachyin/mindvlm/tree/main)

This is the official implementation of **MindVLM**, presented at **NeurIPS 2026**. In the Natural Scenes Dataset (NSD), subjects view *cropped* MS-COCO images, while the captions used as targets by brain-captioning methods describe the *full* scene. MindVLM reformulates brain captioning as **Neural-Grounded Visual Captioning**: instead of regressing fMRI onto text, it uses each subject's brain activity to select the visual tokens of the stimulus that are supported by neural evidence, and has a frozen vision-language model (VLM) describe the image from that evidence. Training is text-free and needs no LLM, and the same recipe works with LLaVA-1.5, Qwen2.5-VL and Gemma3.

![mindvlm](poster.png)

## 📢 News
* **Dec. 2026:** 🚀 Code and checkpoints are released!
* **2026:** 🎉 **MindVLM** was accepted at NeurIPS 2026!

---

## 🔍 Overview

MindVLM works in three stages, all run per subject (subj01, subj02, subj05, subj07) and per VLM backbone:

1. **Align** (training). A ViT fMRI encoder maps voxels to neural tokens. Neural tokens and the (precomputed) visual tokens of the frozen VLM image encoder are average-pooled, linearly projected into a shared space and aligned with a symmetric CLIP-style contrastive loss. No text and no LLM are used.
2. **Select** (inference). The local similarity `A = Z_vox Z_img^T` between projected neural tokens and visual tokens is computed for each test image. The top-`q` fraction of (fMRI, visual) token pairs is kept, and every visual token in a retained pair (with a positive similarity) is selected.
3. **Describe** (inference). The frozen VLM encodes the full, unaltered image. When its language model reads the image and the prompt (the prefill pass), an attention mask hides the unselected visual tokens; the subject-specific caption is then generated with standard KV-cached decoding.

Stage 1 is run by `code/main.py`. Stages 2 and 3 are run together, followed by the evaluation of the captions, by a single `code/eval.py` command.

## 🛠️ Environment Setup

We recommend using **Conda**. The LLaVA captioner relies on the LLaVA implementation of `transformers==4.44.2`, whereas Qwen2.5-VL and Gemma3 need `transformers==5.3.0`, so two environments are used:

```bash
# Main environment: data preparation, LLaVA training and evaluation
conda create --name mindvlm python=3.10
conda activate mindvlm
pip install torch==2.2.2 torchvision==0.17.2   # adjust the CUDA build to your hardware
pip install -r requirements.txt
pip install flash-attn==2.5.6 --no-build-isolation   # optional, used for the LLaVA results in the paper

# Second environment: Qwen2.5-VL / Gemma3 feature extraction, training and evaluation
conda create --name mindvlm-qg python=3.10
conda activate mindvlm-qg
pip install torch==2.6.0 torchvision==0.21.0
pip install -r requirements_qwen_gemma.txt
```

The captioning metrics (`pycocoevalcap`) need **Java** (SPICE downloads Stanford CoreNLP automatically on first use).

## 💾 Data & Checkpoints

### 1. Dataset Access
The **Natural Scenes Dataset (NSD)** is the primary dataset used in this work. To access the data, you must follow the official NSD protocol:
* **Terms of Use:** Review and agree to the [NSD Terms and Conditions](https://cvnlab.slite.com/api/s/note/9dgh5HCqgZYhMoAESZBS86/Terms-and-Conditions).
* **Access Form:** Complete the [NSD Data Access Form](https://forms.gle/eT4jHxaWwYUDEf2i9) to request the raw or pre-processed data.

From NSD, `nsddata_stimuli/stimuli/nsd/nsd_stimuli.hdf5` (the 73k stimuli) and `nsddata/experiments/nsd/nsd_stim_info_merged.csv` are needed.

### 2. MindVLM Assets & Weights

| Asset | Description | Link |
| :--- | :--- | :--- |
| **Pre-processed fMRI** | Subject-wise 1D fMRI voxels averaged over repetitions, with the train/test split (shared with iMIND) | [Download](https://huggingface.co/datasets/zachyin/imind/tree/main/nsd/fmri/avg) |
| **MindVLM Encoders** | Stage-1 encoders for 4 subjects x 3 VLM backbones | [Download](https://huggingface.co/datasets/zachyin/mindvlm/tree/main/saved_ckpt) |

The remaining inputs are built with the scripts below.

### 3. Data Preparation
```bash
# MS-COCO reference captions of the 1000 shared test images (from annotations_trainval2017.zip of MS-COCO)
python scripts/prepare_captions.py --coco_ann_dir /path/to/coco/annotations --data_path ./nsd

# Visual tokens of each VLM's frozen image encoder for the 73k NSD stimuli
python scripts/extract_features.py --vlm llava --data_path ./nsd   # mindvlm env    (~172 GB, fp32)
python scripts/extract_features.py --vlm qwen  --data_path ./nsd   # mindvlm-qg env (~118 GB, fp16)
python scripts/extract_features.py --vlm gemma --data_path ./nsd   # mindvlm-qg env (~96 GB, fp16)

# The LLaVA-1.5-7B stage-1 captioner used in the paper (mindvlm env, see FAQs)
python scripts/assemble_llava.py --out ./saved_ckpt/llava_s1
```

### 4. Recommended Directory Structure
To ensure the scripts run correctly without manual path configuration, please organize the downloaded assets as follows:
```
📂 code
📂 scripts
📂 nsd
┣ 📂 fmri
┃   ┣ 📜 nsd_stim_info_merged.csv                 # NSD stimulus information (nsdId, cocoId, crop loss)
┃   ┗ 📂 avg
┃       ┣ 📜 betas_train_meta.pt                  # a list of (subj_id, fmri_id, nsd_id)
┃       ┣ 📜 betas_test_meta.pt
┃       ┣ 📜 subj01_fp32_renorm.hdf5              # 1d fmri data for subj01
┃       ┣ 📜 subj02_fp32_renorm.hdf5
┃       ┣ 📜 subj05_fp32_renorm.hdf5
┃       ┗ 📜 subj07_fp32_renorm.hdf5
┗ 📂 stimuli
    ┣ 📜 nsd_stimuli.hdf5                         # 73k NSD images (425x425)
    ┣ 📜 coco_caption.pt                          # MS-COCO captions of the test images
    ┣ 📂 clip_feature
    ┃   ┗ 📜 llava_pre_proj_577_1024_fp32.hdf5    # LLaVA-1.5 (CLIP ViT-L/14-336) visual tokens
    ┣ 📂 qwen2_5_feature
    ┃   ┗ 📜 qwen_post_merge_225_3k_fp16.hdf5     # Qwen2.5-VL visual tokens
    ┗ 📂 gemma_feature
        ┗ 📜 siglip_post_proj_256_2560_fp16.hdf5  # Gemma3 (SigLIP) visual tokens
📂 results
📂 saved_ckpt
┣ 📂 llava_s1                                     # LLaVA-1.5-7B stage-1 captioner (scripts/assemble_llava.py)
┣ 📂 llava
┃   ┣ 📂 subj01
┃   ┃   ┣ 📜 config.yml                           # config file
┃   ┃   ┗ 📜 last.pth.tar                         # MindVLM encoder of subj01 (LLaVA visual space)
┃   ┗ 📂 subj02, subj05, subj07
┣ 📂 qwen                                         # same layout
┗ 📂 gemma                                        # same layout
```

## 🔥 Model Training

Stage 1 trains one encoder per subject and backbone (150 epochs on a single GPU, about 35-50 minutes per encoder on an NVIDIA RTX 6000 Ada). The hyper-parameters are in `code/config.py` (`Config_MindVLM`) and can be overridden from the command line:

```bash
python code/main.py --vlm llava --subj 1          # --vlm llava | qwen | gemma, --subj 1 | 2 | 5 | 7
```

As for the paper, train the LLaVA encoders in the `mindvlm` environment and the Qwen2.5-VL / Gemma3 encoders in `mindvlm-qg`. Training is deterministic: with the same environment and GPU type it reproduces our checkpoints bit for bit, while other PyTorch versions or GPUs give slightly different weights with the same captioning performance in our tests.

Multi-GPU training (DDP):
```bash
export NCCL_P2P_DISABLE=1
python -m torch.distributed.launch --nproc_per_node=2 code/main.py --vlm llava --subj 1
```

### 📈 Monitoring & Checkpoints
* **Checkpoints:** Models are saved to `./results/<vlm>/subj0X/<time>/`. All results in the paper use `last.pth.tar` (the last epoch).
* **Tracking:** Training statistics are printed every epoch, and logged to **WandB** with `--use_wandb`.

## 🎯 Model Evaluation

`code/eval.py` runs stages 2 and 3 and the evaluation of one subject in one go: it loads the trained encoder of the subject (`saved_ckpt/<vlm>/subj0X/last.pth.tar`), computes the local similarity of the 1000 test images, selects the visual tokens at the given `q`, captions the images with the frozen VLM and scores the captions against the MS-COCO references.

| Result in the paper | Command |
| :--- | :--- |
| Table 1, MindVLM (per backbone) | `python code/eval.py --vlm llava --subj 1 --top_q 0.7` |
| Table 1, Original (per backbone) | `python code/eval.py --vlm llava --no_mask` |
| Table 3 and MindVLM* (A.6) | `python code/eval.py --vlm llava --subj 1 --top_q 0.35 --splits whole noloss` |

* The paper reports the mean over `--subj 1`, `2`, `5` and `7`. The base VLM (`--no_mask`) sees the full images, which are the same for all subjects, so it is run once.
* Run `eval.py` with `--vlm qwen` and `--vlm gemma` in the `mindvlm-qg` environment.
* `--splits` sets the test images that are scored: the whole test set (`whole`, default) and the images without / with semantic loss (`noloss` / `loss`, from the `loss` column of `nsd_stim_info_merged.csv`).
* `--ckpt` evaluates your own encoder, e.g. `--ckpt ./results/llava/subj01/<time>/last.pth.tar`.
* The captions, the NSD ids of the images and the metrics are saved to `results/<vlm>/captions/subj01_q0.7.json` (`base.json` for the base VLM).

## 💬 FAQs

**Which VLM checkpoints are used?** Qwen2.5-VL and Gemma3 use `Qwen/Qwen2.5-VL-7B-Instruct` and `google/gemma-3-4b-it` from the Hugging Face Hub. For LLaVA we follow MindLLM and use the **stage-1 (feature-alignment) checkpoint of LLaVA-v1.5-7B**, not the instruction-tuned LLaVA-v1.5-7B release. Stage 1 trains only the projector, so this checkpoint is the CLIP ViT-L/14-336 vision tower, the stage-1 projector (`liuhaotian/llava-v1.5-mlp2x-336px-pretrain-vicuna-7b-v1.5`) and the frozen `lmsys/vicuna-7b-v1.5` language model. `scripts/assemble_llava.py` builds it from these public weights into `saved_ckpt/llava_s1`.

**Which visual tokens are used for each backbone?** LLaVA: the 576 patch tokens of CLIP's penultimate layer, before the projector. Qwen2.5-VL: the 225 tokens after the patch merger. Gemma3: the 256 tokens after the multimodal projector of `google/gemma-3-4b-pt` (whose SigLIP tower is identical to that of `gemma-3-4b-it`).

**What does `--mask_mode` do?** The selection is applied through the attention mask of the language model. With `--mask_mode prefill` (default, used for all results in the paper), the mask is applied in the prefill pass that encodes the image and the prompt, so the language model's representation of the prompt and the first caption token depend only on the selected visual tokens; later decoding steps attend to the full KV cache, as in standard decoding. `--mask_mode all` also hides the unselected visual tokens at every decoding step.

**Can I use the iMIND data?** Yes. The pre-processed fMRI of iMIND is the same, and both `betas_{train,test}_meta.pt` and `{train,test}_meta.pt` file names are accepted.

## ✍️ Citation
If you find this work or code useful for your research, please cite our paper. Thanks!
```
@inproceedings{yin2026mindvlm,
  title={MindVLM: Neural-Grounded Visual Captioning via Subject-Aware Semantic Evidence Selection},
  author={Yin, Zixiang and Wang, Yu-Ping and Ding, Zhengming},
  booktitle={The Fortieth Annual Conference on Neural Information Processing Systems},
  year={2026}
}
```

## 🙏 Acknowledgements
This work was supported by the U.S. National Science Foundation under Grant Nos. 2543694 and 2531809. We thank the authors of [NSD](https://naturalscenesdataset.org/), [MS-COCO](https://cocodataset.org/), [LLaVA](https://github.com/haotian-liu/LLaVA), [Qwen2.5-VL](https://github.com/QwenLM/Qwen2.5-VL), [Gemma 3](https://ai.google.dev/gemma), [MindLLM](https://github.com/Graph-and-Geometric-Learning/MindLLM), [MAE](https://github.com/facebookresearch/mae) and [pycocoevalcap](https://github.com/salaniz/pycocoevalcap) for releasing their data and code.
