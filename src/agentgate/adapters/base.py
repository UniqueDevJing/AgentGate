"""Adapter protocol separating AgentGate from any specific agent framework."""

from __future__ import annotations

from abc import ABC, abstractmethod

from ..models import TurnResult


class TargetAdapter(ABC):
    """Normalized interface for executing one turn against a target agent."""

    @property
    @abstractmethod
    def target_name(self) -> str:
        """Human-readable identifier recorded in RunReport."""

    @abstractmethod
    async def run_turn(
        self,
        *,
        session_id: str,
        message: str,
        history: list[dict[str, str]],
        user_id: str | None = None,
    ) -> TurnResult:
        """Send one message inside a multi-turn session and return a normalized TurnResult."""
