"""Qwen2.5-VL with neural-grounded visual token selection (requires transformers==5.3.0)."""
import torch
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration, Qwen2_5_VLModel
from transformers.cache_utils import Cache
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLModelOutputWithPast
from transformers.processing_utils import Unpack
from transformers.utils import TransformersKwargs


class Qwen2_5_VLForConditionalGenerationWithVisualMask(Qwen2_5_VLForConditionalGeneration):

    def __init__(self, config):
        super().__init__(config)
        self.model = Qwen2_5_VLModelWithVisualMask(config)

        self.post_init()

    def prepare_inputs_for_generation(
        self,
        input_ids,
        past_key_values=None,
        attention_mask=None,
        inputs_embeds=None,
        cache_position=None,
        position_ids=None,
        use_cache=True,
        pixel_values=None,
        pixel_values_videos=None,
        image_grid_thw=None,
        video_grid_thw=None,
        second_per_grid_ts=None,
        is_first_iteration=False,
        visual_masks=None,
        **kwargs,
    ):
        # Overwritten -- in specific circumstances we don't want to forward image inputs to the model

        model_inputs = super().prepare_inputs_for_generation(
            input_ids,
            past_key_values=past_key_values,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            cache_position=cache_position,
            position_ids=position_ids,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            second_per_grid_ts=second_per_grid_ts,
            use_cache=use_cache,
            is_first_iteration=is_first_iteration,
            **kwargs,
        )

        if not is_first_iteration and use_cache:
            model_inputs["pixel_values"] = None
            model_inputs["pixel_values_videos"] = None

        if visual_masks is not None:
            model_inputs["visual_masks"] = visual_masks
        return model_inputs


class Qwen2_5_VLModelWithVisualMask(Qwen2_5_VLModel):
    """Hides the visual tokens not kept by `visual_masks` ([B, 225] bool) from the language model.

    mask_mode='prefill': the mask is applied to the attention mask of the multimodal prompt (the
        setting used for the paper); later decoding steps attend to the full KV cache.
    mask_mode='all': the mask is also applied at every decoding step.
    """
    mask_mode = 'prefill'
    _visual_token_loc = None

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        use_cache: bool | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        return_dict: bool | None = None,
        pixel_values: torch.Tensor | None = None,
        pixel_values_videos: torch.FloatTensor | None = None,
        image_grid_thw: torch.LongTensor | None = None,
        video_grid_thw: torch.LongTensor | None = None,
        rope_deltas: torch.LongTensor | None = None,
        mm_token_type_ids: torch.IntTensor | None = None,
        cache_position: torch.LongTensor | None = None,
        second_per_grid_ts: torch.Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | Qwen2_5_VLModelOutputWithPast:

        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)

        if pixel_values is not None:
            image_embeds = self.get_image_features(pixel_values, image_grid_thw, return_dict=True).pooler_output
            image_embeds = torch.cat(image_embeds, dim=0).to(inputs_embeds.device, inputs_embeds.dtype)
            image_mask, _ = self.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds, image_features=image_embeds
            )
            inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)

            visual_image_token_loc = image_mask.any(-1)

        if pixel_values_videos is not None:
            video_embeds = self.get_video_features(pixel_values_videos, video_grid_thw, return_dict=True).pooler_output
            video_embeds = torch.cat(video_embeds, dim=0).to(inputs_embeds.device, inputs_embeds.dtype)
            _, video_mask = self.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds, video_features=video_embeds
            )
            inputs_embeds = inputs_embeds.masked_scatter(video_mask, video_embeds)

        if position_ids is None:
            position_ids = self.compute_3d_position_ids(
                input_ids=input_ids,
                image_grid_thw=image_grid_thw,
                video_grid_thw=video_grid_thw,
                second_per_grid_ts=second_per_grid_ts,
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                mm_token_type_ids=mm_token_type_ids,
            )

        # hide the visual tokens that are not supported by the neural response
        # (after the position ids are computed, so positions are those of the full image)
        visual_mask = kwargs.pop('visual_masks', None)
        if visual_mask is not None and pixel_values is not None:
            visual_mask = visual_mask.to(attention_mask.device, attention_mask.dtype)
            attention_mask = attention_mask.clone()
            for _b in range(len(attention_mask)): attention_mask[_b, visual_image_token_loc[_b]] = visual_mask[_b]
            self._visual_token_loc = visual_image_token_loc
        elif pixel_values is not None:
            self._visual_token_loc = None
        elif visual_mask is not None and self.mask_mode == 'all' and self._visual_token_loc is not None:
            # decoding step: hide the same visual tokens of the cached prompt
            visual_mask = visual_mask.to(attention_mask.device, attention_mask.dtype)
            attention_mask = attention_mask.clone()
            prompt_mask = attention_mask[:, :self._visual_token_loc.shape[1]]
            for _b in range(len(attention_mask)): prompt_mask[_b, self._visual_token_loc[_b]] = visual_mask[_b]

        outputs = self.language_model(
            input_ids=None,
            position_ids=position_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=True,
            cache_position=cache_position,
            **kwargs,
        )

        output = Qwen2_5_VLModelOutputWithPast(
            last_hidden_state=outputs.last_hidden_state,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            rope_deltas=self.rope_deltas,
        )
        return output if return_dict else output.to_tuple()


class QwenCaptioner:
    def __init__(self, ckpt, device, mask_mode='prefill', prompt=None, max_new_tokens=None):
        self.device = device
        self.processor = AutoProcessor.from_pretrained(ckpt)
        self.processor.tokenizer.padding_side = "left"
        self.model = Qwen2_5_VLForConditionalGenerationWithVisualMask.from_pretrained(
            ckpt,
            dtype=torch.bfloat16,
        ).to(device).eval()
        self.model.model.mask_mode = mask_mode
        self.prompt = prompt
        self.max_new_tokens = max_new_tokens

    @torch.no_grad()
    def generate(self, images, visual_masks=None):
        msgs = [
            [{
                "role": "user",
                "content": [
                    {"type": "image", "image": img},
                    {"type": "text", "text": self.prompt}
                ],
            }] for img in images]

        inputs = self.processor.apply_chat_template(
            msgs,
            fps=1,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            padding=True,
            return_tensors="pt"
        ).to(self.device)
        inputs['visual_masks'] = visual_masks.to(self.device) if visual_masks is not None else None

        with torch.amp.autocast('cuda'):
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens)

        gids = [out[i, len(inputs.input_ids[i]):] for i in range(len(msgs))]
        return self.processor.batch_decode(gids, skip_special_tokens=True, clean_up_tokenization_spaces=True)
