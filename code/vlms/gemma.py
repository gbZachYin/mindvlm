"""Gemma3 with neural-grounded visual token selection (requires transformers==5.3.0)."""
import torch
from transformers import AutoProcessor, Gemma3ForConditionalGeneration, Gemma3Model
from transformers.cache_utils import Cache
from transformers.models.gemma3.modeling_gemma3 import Gemma3ModelOutputWithPast, create_causal_mask_mapping
from transformers.processing_utils import Unpack
from transformers.utils import TransformersKwargs


class Gemma3ForConditionalGenerationWithVisualMask(Gemma3ForConditionalGeneration):

    def __init__(self, config):
        super().__init__(config)
        self.model = Gemma3ModelWithVisualMask(config)

        self.post_init()

    def prepare_inputs_for_generation(
        self,
        input_ids,
        past_key_values=None,
        inputs_embeds=None,
        cache_position=None,
        position_ids=None,
        pixel_values=None,
        attention_mask=None,
        token_type_ids=None,
        use_cache=True,
        logits_to_keep=None,
        labels=None,
        is_first_iteration=False,
        visual_masks=None,
        **kwargs,
    ):
        # Overwritten -- custom `pixel_values` handling
        model_inputs = super().prepare_inputs_for_generation(
            input_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache_position=cache_position,
            use_cache=use_cache,
            logits_to_keep=logits_to_keep,
            token_type_ids=token_type_ids,
            is_first_iteration=is_first_iteration,
            **kwargs,
        )

        # Pixel values are used only in the first iteration if available
        # In subsequent iterations, they are already merged with text and cached
        if is_first_iteration or not use_cache:
            model_inputs["pixel_values"] = pixel_values

        if visual_masks is not None:
            model_inputs["visual_masks"] = visual_masks
        return model_inputs


class Gemma3ModelWithVisualMask(Gemma3Model):
    """Hides the visual tokens not kept by `visual_masks` ([B, 256] bool) from the language model.

    mask_mode='prefill': the mask is applied to the attention mask of the multimodal prompt (the
        setting used for the paper); later decoding steps attend to the full KV cache.
    mask_mode='all': the mask is also applied at every decoding step.
    """
    mask_mode = 'prefill'
    _visual_token_loc = None

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        pixel_values: torch.FloatTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        token_type_ids: torch.LongTensor | None = None,
        cache_position: torch.LongTensor | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        **lm_kwargs: Unpack[TransformersKwargs],
    ) -> tuple | Gemma3ModelOutputWithPast:

        visual_mask = lm_kwargs.pop('visual_masks', None)

        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        # Replace image id with PAD if the image token if OOV, to avoid index-errors
        if input_ids is not None and self.config.image_token_id >= self.vocab_size:
            special_image_mask = input_ids == self.config.image_token_id
            llm_input_ids = input_ids.clone()
            llm_input_ids[special_image_mask] = 0
        else:
            llm_input_ids = input_ids

        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(llm_input_ids)

        if cache_position is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            cache_position = torch.arange(
                past_seen_tokens, past_seen_tokens + inputs_embeds.shape[1], device=inputs_embeds.device
            )

        # Merge text and images
        if pixel_values is not None:
            image_features = self.get_image_features(pixel_values, return_dict=True).pooler_output
            image_features = image_features.to(inputs_embeds.device, inputs_embeds.dtype)
            special_image_mask = self.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds, image_features=image_features
            )
            inputs_embeds = inputs_embeds.masked_scatter(special_image_mask, image_features)
            # hide the visual tokens that are not supported by the neural response
            self._visual_token_loc = None
            if visual_mask is not None:
                visual_image_token_loc = special_image_mask.any(-1)
                visual_mask = visual_mask.to(attention_mask.device, attention_mask.dtype)
                attention_mask = attention_mask.clone()
                for _b in range(len(attention_mask)): attention_mask[_b, visual_image_token_loc[_b]] = visual_mask[_b]
                self._visual_token_loc = visual_image_token_loc
        elif visual_mask is not None and self.mask_mode == 'all' and self._visual_token_loc is not None:
            # decoding step: hide the same visual tokens of the cached prompt
            if isinstance(attention_mask, dict):
                raise NotImplementedError("mask_mode='all' needs a 2D attention mask (dynamic cache)")
            visual_mask = visual_mask.to(attention_mask.device, attention_mask.dtype)
            attention_mask = attention_mask.clone()
            prompt_mask = attention_mask[:, :self._visual_token_loc.shape[1]]
            for _b in range(len(attention_mask)): prompt_mask[_b, self._visual_token_loc[_b]] = visual_mask[_b]

        # It may already have been prepared by e.g. `generate`
        if not isinstance(causal_mask_mapping := attention_mask, dict):
            causal_mask_mapping = create_causal_mask_mapping(
                self.config,
                inputs_embeds,
                attention_mask,
                cache_position,
                past_key_values,
                position_ids,
                token_type_ids,
                pixel_values,
                is_training=self.training,
            )

        outputs = self.language_model(
            attention_mask=causal_mask_mapping,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            return_dict=True,
            cache_position=cache_position,
            **lm_kwargs,
        )

        return Gemma3ModelOutputWithPast(
            last_hidden_state=outputs.last_hidden_state,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            image_hidden_states=image_features if pixel_values is not None else None,
        )


class GemmaCaptioner:
    def __init__(self, ckpt, device, mask_mode='prefill', prompt=None, max_new_tokens=None):
        self.device = device
        self.processor = AutoProcessor.from_pretrained(ckpt)
        self.model = Gemma3ForConditionalGenerationWithVisualMask.from_pretrained(
            ckpt,
            dtype=torch.bfloat16,
        ).to(device).eval()
        self.model.model.mask_mode = mask_mode
        self.prompt = prompt
        self.max_new_tokens = max_new_tokens

    @torch.inference_mode()
    def generate(self, images, visual_masks=None):
        msgs = [
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": img},
                        {"type": "text", "text": self.prompt}
                    ],
                }
            ] for img in images]

        inputs = self.processor.apply_chat_template(
            msgs,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt"
        ).to(self.device, dtype=torch.bfloat16)
        inputs['visual_masks'] = visual_masks.to(self.device) if visual_masks is not None else None

        with torch.amp.autocast('cuda'):
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
            gids = out[:, inputs["input_ids"].shape[-1]:]

        return self.processor.batch_decode(gids, skip_special_tokens=True)
