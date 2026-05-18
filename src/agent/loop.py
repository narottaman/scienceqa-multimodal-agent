"""
loop.py — Multimodal ReAct agent loop for ScienceQA.

Architecture:
    for each ScienceQASample:
        1. Build initial prompt (system + user + image)
        2. Generate model output
        3. Parse: Thought / Action / Action Input  OR  Final Answer
        4. If tool call → run tool, append Observation, go to 2
        5. If Final Answer OR max_steps → return answer + full trace

Why it exists: the ReAct loop is the runtime "brain" of the agent.
Separating it from tools (tools.py) and parsing (parser.py) keeps each
component independently testable and swappable.
"""
from __future__ import annotations
import logging
import time
from dataclasses import dataclass, field
from typing import Optional

import torch
from transformers import AutoModelForVision2Seq, AutoProcessor

from src.agent.memory import AgentMemory
from src.agent.parser import ParsedStep, parse_model_output, extract_answer_letter
from src.agent.prompt_templates import build_react_prompt
from src.agent.tools import ToolRegistry
from src.data.schema import AgentTrace, ScienceQASample, TraceStep
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


@dataclass
class AgentConfig:
    max_steps: int = 8
    max_new_tokens_per_step: int = 256
    temperature: float = 0.1
    do_sample: bool = True
    device: str = "cuda"


class MultimodalReActAgent:
    """
    Qwen2-VL-powered ReAct agent for ScienceQA multiple-choice questions.

    Args:
        model: loaded Qwen2-VL model (with or without LoRA adapter)
        processor: matching AutoProcessor
        tool_registry: ToolRegistry with ImageAnalyzer, Calculator, CodeExecutor
        config: AgentConfig
    """

    def __init__(
        self,
        model: AutoModelForVision2Seq,
        processor: AutoProcessor,
        tool_registry: ToolRegistry,
        config: Optional[AgentConfig] = None,
    ):
        self.model = model
        self.processor = processor
        self.tool_registry = tool_registry
        self.config = config or AgentConfig()
        self.memory = AgentMemory()

    # ── Main entry point ──────────────────────────────────────────────────────

    def run(self, sample: ScienceQASample) -> AgentTrace:
        """
        Run the full ReAct loop on one ScienceQA sample.

        Returns:
            AgentTrace with all steps and the final answer.
        """
        trace = AgentTrace(
            sample_id=sample.sample_id,
            question=sample.question,
            correct_answer=sample.answer_text,
        )

        # Initialise memory with the initial prompt
        initial_messages = build_react_prompt(sample)
        self.memory.initialise(initial_messages)

        final_answer: Optional[str] = None

        for step_idx in range(self.config.max_steps):
            logger.debug("Step %d/%d", step_idx + 1, self.config.max_steps)

            # ── Generate ──────────────────────────────────────────────────────
            raw_output = self._generate(sample)
            parsed: ParsedStep = parse_model_output(raw_output)

            trace_step = TraceStep(
                step_idx=step_idx,
                thought=parsed.thought,
                action=parsed.action or "",
                action_input=parsed.action_input,
                observation="",
            )

            # ── Final answer ──────────────────────────────────────────────────
            if parsed.is_final:
                final_answer = parsed.final_answer
                trace.steps.append(trace_step)
                break

            # ── Tool call ─────────────────────────────────────────────────────
            if parsed.action:
                observation = self.tool_registry.call(
                    parsed.action,
                    parsed.action_input,
                    image=sample.image,      # ImageAnalyzer uses this kwarg
                )
                trace_step.observation = observation
                self.memory.add_assistant_turn(raw_output)
                self.memory.add_observation(parsed.action, observation)
                trace.tool_calls += 1
            else:
                # Model didn't follow the format — try to extract a bare letter
                extracted = extract_answer_letter(raw_output)
                if extracted:
                    final_answer = extracted
                    trace_step.thought = raw_output
                    trace.steps.append(trace_step)
                    break
                # Otherwise append as assistant turn and continue
                self.memory.add_assistant_turn(raw_output)

            trace.steps.append(trace_step)

        # ── Resolve final answer ──────────────────────────────────────────────
        if final_answer is None:
            # Max steps reached: extract from last output
            final_answer = extract_answer_letter(raw_output) or "?"

        labels = "ABCDEFGH"
        correct_letter = labels[sample.answer]
        trace.final_answer = final_answer
        trace.is_correct = (final_answer.upper() == correct_letter.upper())
        trace.num_steps = len(trace.steps)

        logger.debug(
            "Sample %d | predicted=%s | correct=%s | steps=%d",
            sample.sample_id, final_answer, correct_letter, trace.num_steps,
        )
        return trace

    # ── Generation helper ─────────────────────────────────────────────────────

    def _generate(self, sample: ScienceQASample) -> str:
        """Run one forward pass and return the raw generated text."""
        messages = self.memory.get_messages()
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        images = [sample.image] if sample.has_image else None

        inputs = self.processor(
            text=[text],
            images=images,
            return_tensors="pt",
        ).to(self.config.device)

        with torch.inference_mode():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.config.max_new_tokens_per_step,
                do_sample=self.config.do_sample,
                temperature=self.config.temperature if self.config.do_sample else 1.0,
                pad_token_id=self.processor.tokenizer.eos_token_id,
            )

        new_tokens = output_ids[:, inputs["input_ids"].shape[1]:]
        return self.processor.decode(new_tokens[0], skip_special_tokens=True).strip()
