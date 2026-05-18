"""
memory.py — In-context memory buffer for the ReAct agent.

Why it exists: the agent must keep the full conversation history
(messages list) to pass back to the model each step. This module
manages that list with a configurable truncation strategy so we don't
blow the context window on long traces.
"""
from __future__ import annotations
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Literal


TruncateStrategy = Literal["fifo", "keep_first"]


@dataclass
class AgentMemory:
    """
    Stores the evolving messages list for one agent episode.

    Args:
        max_observations: max number of Observation turns to keep.
        truncate_strategy: 'fifo' drops oldest observations;
                           'keep_first' always keeps the first observation.
    """
    max_observations: int = 10
    truncate_strategy: TruncateStrategy = "fifo"

    _messages: list[dict] = field(default_factory=list, repr=False)
    _observation_indices: list[int] = field(default_factory=list, repr=False)

    def initialise(self, messages: list[dict]) -> None:
        """Set the initial prompt messages (system + user)."""
        self._messages = deepcopy(messages)
        self._observation_indices = []

    def add_assistant_turn(self, text: str) -> None:
        """Append the model's raw output as an assistant message."""
        self._messages.append({
            "role": "assistant",
            "content": [{"type": "text", "text": text}],
        })

    def add_observation(self, tool_name: str, observation: str) -> None:
        """Append a tool observation and apply truncation if needed."""
        obs_msg = {
            "role": "user",
            "content": [{"type": "text", "text": f"Observation ({tool_name}): {observation}"}],
        }
        self._messages.append(obs_msg)
        self._observation_indices.append(len(self._messages) - 1)
        self._truncate_if_needed()

    def get_messages(self) -> list[dict]:
        """Return the current messages list (safe copy)."""
        return deepcopy(self._messages)

    @property
    def num_observations(self) -> int:
        return len(self._observation_indices)

    def _truncate_if_needed(self) -> None:
        if len(self._observation_indices) <= self.max_observations:
            return

        if self.truncate_strategy == "fifo":
            # Drop the oldest observation message
            oldest_idx = self._observation_indices.pop(0)
            self._messages.pop(oldest_idx)
            # Shift all stored indices down by 1
            self._observation_indices = [i - 1 for i in self._observation_indices]
        # keep_first: never truncate the first, drop the second-oldest
        elif self.truncate_strategy == "keep_first" and len(self._observation_indices) > 1:
            drop_idx = self._observation_indices.pop(1)
            self._messages.pop(drop_idx)
            self._observation_indices = [self._observation_indices[0]] + [
                i - 1 for i in self._observation_indices[1:]
            ]
