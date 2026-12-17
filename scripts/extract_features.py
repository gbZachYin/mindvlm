"""Extract the visual tokens of a VLM's frozen image encoder for the 73k NSD stimuli (used in stage 1/2).

    llava: CLIP ViT-L/14-336 of llava-hf/llava-1.5-7b-hf, penultimate layer (577 x 1024 incl. CLS, fp32)
    qwen : Qwen/Qwen2.5-VL-7B-Instruct ViT after the patch merger (225 x 3584, fp16)
    gemma: SigLIP + multimodal projector of google/gemma-3-4b-pt (256 x 2560, fp16)

The output path/key match code/config.py (VISUAL_FEATURES). Run 'llava' in the main environment
(transformers==4.44.2) and 'qwen'/'gemma' in the Qwen/Gemma environment (transformers==5.3.0).

    python scripts/extract_features.py --vlm llava --data_path ./nsd
"""
import os
import argparse

import h5py
import numpy as np
import torch
from tqdm import trange

OUTPUTS = {  # path relative to <data_path>/stimuli, token shape, dtype
    'llava': ('clip_feature/llava_pre_proj_577_1024_fp32.hdf5', (577, 1024), np.float32),
    'qwen': ('qwen2_5_feature/qwen_post_merge_225_3k_fp16.hdf5', (225, 3584), np.float16),
    'gemma': ('gemma_feature/siglip_post_proj_256_2560_fp16.hdf5', (256, 2560), np.float16),
}
# Batch sizes used for the released features (GPU kernels, hence the last bits of the features, depend on it)
BATCH_SIZE = {'llava': 500, 'qwen': 500, 'gemma': 250}


def open_stimuli(data_path):
    """The 73k NSD stimuli (uint8 [73000, 425, 425, 3]) from nsd_stimuli.hdf5 or 73k_425_uint8.pt."""
    hdf5 = os.path.join(data_path, 'stimuli', 'nsd_stimuli.hdf5')
    if os.path.exists(hdf5):
        return h5py.File(hdf5, 'r')['imgBrick']
    return torch.load(os.path.join(data_path, 'stimuli', '73k_425_uint8.pt'), mmap=True, weights_only=True)


def build_encoder(vlm, device):
    """Returns encode(images uint8 [B, H, W, 3]) -> visual tokens [B, N, D]."""
    if vlm == 'llava':
        from transformers import AutoProcessor, LlavaForConditionalGeneration
        processor = AutoProcessor.from_pretrained('llava-hf/llava-1.5-7b-hf', revision='a272c74').image_processor
        model = LlavaForConditionalGeneration.from_pretrained(
            'llava-hf/llava-1.5-7b-hf', torch_dtype=torch.float32).vision_tower.to(device).eval()

        def encode(images):
            inputs = processor(images=images, return_tensors='pt')
            return model(**{k: v.to(device) for k, v in inputs.items()}, output_hidden_states=True).hidden_states[-2]

    elif vlm == 'qwen':
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        model_id = 'Qwen/Qwen2.5-VL-7B-Instruct'
        processor = AutoProcessor.from_pretrained(model_id).image_processor
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_id, dtype=torch.bfloat16).model.to(device).eval()

        def encode(images):
            inputs = processor(images=images, return_tensors='pt')
            feats = model.get_image_features(**{k: v.to(device) for k, v in inputs.items()}, return_dict=True).pooler_output
            return torch.stack(list(feats)) if isinstance(feats, (list, tuple)) else feats.reshape(len(images), -1, feats.shape[-1])

    elif vlm == 'gemma':
        from transformers import AutoProcessor, Gemma3ForConditionalGeneration
        model_id = 'google/gemma-3-4b-pt'
        processor = AutoProcessor.from_pretrained(model_id).image_processor
        model = Gemma3ForConditionalGeneration.from_pretrained(model_id, dtype=torch.bfloat16).model.to(device).eval()

        def encode(images):
            inputs = processor(images=images, return_tensors='pt')
            return model.get_image_features(pixel_values=inputs['pixel_values'].to(device), return_dict=True).pooler_output

    else:
        raise ValueError(f'Unknown VLM {vlm}')
    return encode


@torch.no_grad()
def main(args):
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    rel_path, shape, dtype = OUTPUTS[args.vlm]
    out_file = args.out or os.path.join(args.data_path, 'stimuli', rel_path)
    os.makedirs(os.path.dirname(out_file), exist_ok=True)

    stimuli = open_stimuli(args.data_path)
    n_images = args.n_images or len(stimuli)
    batch_size = args.batch_size or BATCH_SIZE[args.vlm]
    encode = build_encoder(args.vlm, device)

    with h5py.File(out_file, 'w') as f:
        dset = f.create_dataset('feat', shape=(n_images, *shape), dtype=dtype)
        for start in trange(0, n_images, batch_size):
            end = min(start + batch_size, n_images)
            images = torch.as_tensor(np.asarray(stimuli[start:end]))
            feats = encode(images)
            assert tuple(feats.shape[1:]) == shape, f'unexpected feature shape {tuple(feats.shape)}'
            dset[start:end] = feats.float().cpu().numpy().astype(dtype)
    print(f'Saved {args.vlm} visual tokens of {n_images} images to {out_file}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser('Extract VLM visual tokens of the NSD stimuli')
    parser.add_argument('--vlm', type=str, required=True, choices=list(OUTPUTS))
    parser.add_argument('--data_path', type=str, default='./nsd')
    parser.add_argument('--out', type=str, default=None)
    parser.add_argument('--batch_size', type=int, default=None, help='default: 500 (llava, qwen), 250 (gemma)')
    parser.add_argument('--n_images', type=int, default=None, help='only the first N stimuli (for testing)')
    main(parser.parse_args())
