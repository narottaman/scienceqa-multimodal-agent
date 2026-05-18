"""
preprocessor.py — Converts ScienceQASample objects into model-ready
input dicts for Qwen2-VL (text+vision tokens).

Why it exists: Qwen2-VL requires a specific chat template with
<|vision_start|>...<|vision_end|> tokens and the processor's
apply_chat_template. Keeping this logic here (not in the trainer or
collator) makes it independently testable.
"""
from __future__ import annotations
import logging
from typing import Optional

from transformers import AutoProcessor

from src.data.schema import ScienceQASample
from src.agent.prompt_templates import build_sft_prompt

logger = logging.getLogger(__name__)


class ScienceQAPreprocessor:
    """
    Wraps the Qwen2-VL processor to convert ScienceQASample → model inputs.

    Usage:
        proc = ScienceQAPreprocessor.from_pretrained("Qwen/Qwen2-VL-7B-Instruct")
        inputs = proc.encode(sample)
    """

    def __init__(
        self,
        processor: AutoProcessor,
        max_seq_length: int = 2048,
        max_pixels: int = 1_003_520,
        min_pixels: int = 3_136,
    ):
        self.processor = processor
        self.max_seq_length = max_seq_length
        self.max_pixels = max_pixels
        self.min_pixels = min_pixels

    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: str,
        cache_dir: Optional[str] = None,
        **kwargs,
    ) -> "ScienceQAPreprocessor":
        processor = AutoProcessor.from_pretrained(
            model_name_or_path,
            cache_dir=cache_dir,
            trust_remote_code=True,
        )
        # Override image resolution bounds via processor config
        processor.image_processor.max_pixels = kwargs.get("max_pixels", 1_003_520)
        processor.image_processor.min_pixels = kwargs.get("min_pixels", 3_136)
        return cls(processor, **{k: v for k, v in kwargs.items() if k in cls.__init__.__code__.co_varnames})

    def encode(self, sample: ScienceQASample, add_labels: bool = True) -> dict:
        """
        Encode one ScienceQASample into model inputs.

        Returns dict with keys: input_ids, attention_mask, pixel_values (opt),
        image_grid_thw (opt), labels (if add_labels=True).
        """
        messages = build_sft_prompt(sample)

        # Build text using the chat template
        text = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=(not add_labels),
        )

        images = [sample.image] if sample.has_image else None

        inputs = self.processor(
            text=[text],
            images=images,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=self.max_seq_length,
        )

        # Squeeze batch dim (we collate manually)
        inputs = {k: v.squeeze(0) for k, v in inputs.items()}

        if add_labels:
            # For SFT: mask prompt tokens with -100, only compute loss on answer
            labels = inputs["input_ids"].clone()
            # Find where the answer starts (after <|im_start|>assistant\n)
            answer_start = self._find_answer_start(labels)
            labels[:answer_start] = -100
            inputs["labels"] = labels

        return inputs

    def _find_answer_start(self, input_ids) -> int:
        """
        Find the token index where the assistant response begins.
        Qwen2 uses token id 77091 for '<|im_start|>' and the
        assistant role follows immediately after.
        Returns index after the 'assistant\n' tokens; falls back to 0.
        """
        import torch
        # Look for the last occurrence of <|im_start|> (assistant turn)
        im_start_id = self.processor.tokenizer.convert_tokens_to_ids("<|im_start|>")
        positions = (input_ids == im_start_id).nonzero(as_tuple=True)[0]
        if len(positions) >= 2:
            # The last <|im_start|> opens the assistant turn; skip ~3 tokens
            return int(positions[-1].item()) + 3
        return 0
