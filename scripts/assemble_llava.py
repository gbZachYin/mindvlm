"""Assemble the stage-1 checkpoint of LLaVA-1.5-7B used for the paper's LLaVA results (requires transformers==4.44.2).

This is LLaVA-1.5-7B after stage-1 (feature-alignment) pre-training, as in MindLLM, not the instruction-tuned
release. Stage 1 trains only the projector, so the checkpoint is the LLaVA-1.5 architecture of
llava-hf/llava-1.5-7b-hf (CLIP ViT-L/14-336 vision tower) with
  * the frozen language model, lmsys/vicuna-7b-v1.5, and
  * the stage-1 projector, liuhaotian/llava-v1.5-mlp2x-336px-pretrain-vicuna-7b-v1.5 (mm_projector.bin).
The processor is taken from revision a272c74 of llava-hf/llava-1.5-7b-hf,
which keeps a single <image> placeholder in the prompt (expected by code/vlms/llava.py).

    python scripts/assemble_llava.py --out ./saved_ckpt/llava_s1
"""
import argparse

import torch
from huggingface_hub import hf_hub_download
from transformers import AutoConfig, AutoModelForCausalLM, AutoProcessor, LlavaForConditionalGeneration

LLAVA_ID = 'llava-hf/llava-1.5-7b-hf'
PROCESSOR_REVISION = 'a272c74'
VICUNA_ID = 'lmsys/vicuna-7b-v1.5'
PROJECTOR_ID = 'liuhaotian/llava-v1.5-mlp2x-336px-pretrain-vicuna-7b-v1.5'


def assemble():
    config = AutoConfig.from_pretrained(LLAVA_ID)
    config.mm_use_im_start_end = False
    config.mm_use_im_patch_token = False
    llava = LlavaForConditionalGeneration.from_pretrained(LLAVA_ID, config=config, torch_dtype=torch.bfloat16)

    # language model <- Vicuna-7B-v1.5 (the 64 extra rows of LLaVA's padded vocabulary are kept)
    lm_sd = llava.language_model.state_dict()
    vicuna_sd = AutoModelForCausalLM.from_pretrained(VICUNA_ID, torch_dtype=torch.bfloat16).state_dict()
    lm_sd['model.embed_tokens.weight'][:32000] = vicuna_sd['model.embed_tokens.weight']
    lm_sd['lm_head.weight'][:32000] = vicuna_sd['lm_head.weight']
    for k in vicuna_sd:
        if k not in ['model.embed_tokens.weight', 'lm_head.weight']:
            lm_sd[k] = vicuna_sd[k]
    llava.language_model.load_state_dict(lm_sd)
    del vicuna_sd

    # projector <- LLaVA-1.5 stage-1 (pretraining) projector
    s1_mm_proj_sd = torch.load(hf_hub_download(PROJECTOR_ID, 'mm_projector.bin'), map_location='cpu')
    key_mapping = {
        'model.mm_projector.0.weight': 'linear_1.weight',
        'model.mm_projector.0.bias': 'linear_1.bias',
        'model.mm_projector.2.weight': 'linear_2.weight',
        'model.mm_projector.2.bias': 'linear_2.bias',
    }
    llava.multi_modal_projector.load_state_dict({new: s1_mm_proj_sd[old] for old, new in key_mapping.items()})

    processor = AutoProcessor.from_pretrained(LLAVA_ID, revision=PROCESSOR_REVISION)
    return llava, processor


if __name__ == '__main__':
    parser = argparse.ArgumentParser('Assemble the LLaVA-1.5 captioner')
    parser.add_argument('--out', type=str, default='./saved_ckpt/llava_s1')
    args = parser.parse_args()

    llava, processor = assemble()
    llava.save_pretrained(args.out)
    processor.save_pretrained(args.out)
    print(f'Saved to {args.out}')
