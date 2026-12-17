"""Frozen VLMs whose language model sees only the visual tokens selected from brain activity (see mask_mode).

Each captioner exposes generate(images, visual_masks) -> list of captions, where images is a uint8
tensor [B, H, W, 3] of the unaltered stimuli and visual_masks a bool tensor [B, N_img] (or None for
the base VLM). The image is always encoded in full; the masks only change the attention mask of
the language model.

    llava: transformers==4.44.2 (see requirements.txt)
    qwen, gemma: transformers==5.3.0 (see requirements_qwen_gemma.txt)
"""


def build_captioner(vlm, ckpt, device, mask_mode='prefill', prompt=None, max_new_tokens=None):
    if vlm == 'llava':
        from vlms.llava import LlavaCaptioner as Captioner
    elif vlm == 'qwen':
        from vlms.qwen import QwenCaptioner as Captioner
    elif vlm == 'gemma':
        from vlms.gemma import GemmaCaptioner as Captioner
    else:
        raise ValueError(f'Unknown VLM {vlm}')
    return Captioner(ckpt, device, mask_mode=mask_mode, prompt=prompt, max_new_tokens=max_new_tokens)
