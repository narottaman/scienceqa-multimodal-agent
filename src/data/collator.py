"""
collator.py — Custom DataCollator for Qwen2-VL multimodal batches.

Why it exists: the default HF DataCollatorForSeq2Seq doesn't handle
pixel_values (variable-size image tensors) correctly. This collator pads
text tokens and stacks image tensors separately so the model can receive
both in one forward pass.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Optional
import torch


@dataclass
class MultimodalDataCollator:
    """
    Collates a list of encoded dicts (output of ScienceQAPreprocessor.encode)
    into a single batch dict.

    Handles:
    - input_ids, attention_mask, labels → left-padded to max len in batch
    - pixel_values, image_grid_thw → stacked / concatenated as-is
      (Qwen2-VL packs all images in one flat tensor per batch)
    """
    pad_token_id: int = 0
    label_pad_token_id: int = -100
    max_seq_length: Optional[int] = None

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        batch = {}

        # ── Text tensors ──────────────────────────────────────────────────────
        for key in ("input_ids", "attention_mask", "labels"):
            seqs = [f[key] for f in features if key in f]
            if not seqs:
                continue
            pad_val = self.label_pad_token_id if key == "labels" else self.pad_token_id
            batch[key] = self._pad_sequences(seqs, pad_value=pad_val)

        # ── Vision tensors ────────────────────────────────────────────────────
        pixel_values_list = [f["pixel_values"] for f in features if "pixel_values" in f]
        if pixel_values_list:
            # Qwen2-VL expects all patch tensors concatenated along dim=0
            batch["pixel_values"] = torch.cat(pixel_values_list, dim=0)

        image_grid_list = [f["image_grid_thw"] for f in features if "image_grid_thw" in f]
        if image_grid_list:
            batch["image_grid_thw"] = torch.cat(image_grid_list, dim=0)

        return batch

    @staticmethod
    def _pad_sequences(seqs: list[torch.Tensor], pad_value: int) -> torch.Tensor:
        max_len = max(s.shape[-1] for s in seqs)
        padded = []
        for s in seqs:
            pad_len = max_len - s.shape[-1]
            padded.append(torch.nn.functional.pad(s, (0, pad_len), value=pad_value))
        return torch.stack(padded)
