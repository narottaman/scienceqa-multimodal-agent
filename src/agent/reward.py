"""
reward.py — Reward functions for RL fine-tuning (v2 roadmap).

In v1 (SFT only) these rewards are used only for evaluation logging.
In v2 (GRPO) they will be used as the reward signal for training.

Reward design mirrors the GSM8K repo approach:
  - exact_match_reward: 1.0 if predicted letter == correct letter, else 0.0
  - format_reward: partial credit for following the output format
  - efficiency_reward: bonus for using fewer steps
  - combined_reward: weighted sum of the above
"""
from __future__ import annotations
import re
from dataclasses import dataclass

from src.data.schema import AgentTrace


@dataclass
class RewardWeights:
    exact_match: float = 1.0
    format: float = 0.1
    efficiency: float = 0.05


def exact_match_reward(trace: AgentTrace) -> float:
    """1.0 if the agent's final answer matches the correct answer letter."""
    if trace.final_answer is None:
        return 0.0
    labels = "ABCDEFGH"
    # correct_answer is the text of the right choice; we need the letter
    # AgentTrace stores correct_answer as the text; compare via is_correct flag
    return 1.0 if trace.is_correct else 0.0


def format_reward(raw_output: str) -> float:
    """
    Score how well the model follows the ReAct format.
    Returns a value in [0, 1].
    """
    score = 0.0
    if re.search(r"Thought:", raw_output):
        score += 0.4
    if re.search(r"(Action:|Final Answer:)", raw_output):
        score += 0.4
    if re.search(r"Final Answer:\s*\(?[A-Fa-f]\)?", raw_output):
        score += 0.2     # correct final answer format
    return min(score, 1.0)


def efficiency_reward(trace: AgentTrace, max_steps: int = 8) -> float:
    """
    Bonus for solving the problem in fewer steps.
    Returns 0.0 if incorrect, else a value in (0, 0.5].
    """
    if not trace.is_correct:
        return 0.0
    # Normalise: 1 step → 0.5 bonus, max_steps → 0.0
    step_ratio = max(0.0, 1.0 - (trace.num_steps - 1) / max(max_steps - 1, 1))
    return 0.5 * step_ratio


def combined_reward(
    trace: AgentTrace,
    last_raw_output: str = "",
    weights: RewardWeights = RewardWeights(),
    max_steps: int = 8,
) -> float:
    """
    Weighted combination of all reward components.
    This is the function GRPO will use in v2.
    """
    r = (
        weights.exact_match * exact_match_reward(trace)
        + weights.format * format_reward(last_raw_output)
        + weights.efficiency * efficiency_reward(trace, max_steps)
    )
    return round(r, 4)
