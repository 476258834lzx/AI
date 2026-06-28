"""Lyingman Werewolf engine.

Refactored package entrypoint: importing ``lyingman`` is dependency-light and
does not initialize any LLM/runtime integrations.
"""
from .engine import Camp, GameAction, GameManager, GameSnapshot, Phase, RoleType, StepResult, WerewolfGame

__all__ = [
    "Camp",
    "GameAction",
    "GameManager",
    "GameSnapshot",
    "Phase",
    "StepResult",
    "RoleType",
    "WerewolfGame",
]
