"""Compatibility role exports backed by the refactored engine models."""
from __future__ import annotations

from .engine.models import Camp, GOD_ROLES, ROLE_META, WOLF_ROLES, RoleType

GOOD_ROLE_TYPES: set[RoleType] = {role for role, meta in ROLE_META.items() if meta.base_camp == Camp.GOOD}
WOLF_ROLE_TYPES: set[RoleType] = set(WOLF_ROLES)
GOD_ROLE_TYPES: set[RoleType] = set(GOD_ROLES)
NEUTRAL_ROLE_TYPES: set[RoleType] = {role for role, meta in ROLE_META.items() if meta.base_camp == Camp.NEUTRAL}
ROLE_DISPLAY_NAMES: dict[RoleType, str] = {role: meta.display_name for role, meta in ROLE_META.items()}


def get_camp(role_type: RoleType) -> Camp:
    return ROLE_META[role_type].base_camp


def is_good(role_type: RoleType) -> bool:
    return get_camp(role_type) == Camp.GOOD


def is_wolf(role_type: RoleType) -> bool:
    return ROLE_META[role_type].is_wolf


def is_neutral(role_type: RoleType) -> bool:
    return get_camp(role_type) == Camp.NEUTRAL
