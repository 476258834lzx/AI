"""Role configuration loading.

The project keeps the board setup in ``role_config.yaml``.  PyYAML is not a
runtime requirement for the deterministic engine, so this module contains a
small parser for the controlled YAML subset used by that file.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .models import RoleType


@dataclass(slots=True)
class BoardConfig:
    wolves: list[RoleType]
    goods: list[RoleType]
    neutrals: list[RoleType]

    def all_roles(self) -> list[RoleType]:
        return [*self.wolves, *self.goods, *self.neutrals]


@dataclass(slots=True)
class RoleConfig:
    configs: dict[int, BoardConfig] = field(default_factory=dict)
    special_wolf_replace: dict[int, int] = field(default_factory=dict)
    special_wolf_pool: list[RoleType] = field(default_factory=list)
    neutral_role_pool: list[RoleType] = field(default_factory=list)


def default_config_path() -> Path:
    return Path(__file__).resolve().parents[1] / "role_config.yaml"


def load_role_config(path: str | Path | None = None) -> RoleConfig:
    config_path = Path(path) if path else default_config_path()
    text = config_path.read_text(encoding="utf-8")
    return parse_role_config(text)


def parse_role_config(text: str) -> RoleConfig:
    result = RoleConfig()
    section: str | None = None
    current_count: int | None = None
    current_board: dict[str, list[RoleType]] = {}

    def flush_board() -> None:
        nonlocal current_count, current_board
        if current_count is None:
            return
        result.configs[current_count] = BoardConfig(
            wolves=current_board.get("wolf", []),
            goods=current_board.get("good", []),
            neutrals=current_board.get("neutral", []),
        )
        current_count = None
        current_board = {}

    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        stripped = line.strip()

        if not raw_line.startswith(" ") and stripped.endswith(":"):
            flush_board()
            section = stripped[:-1]
            continue

        if section == "configs":
            if line.startswith("  ") and not line.startswith("    ") and stripped.endswith(":"):
                flush_board()
                current_count = int(stripped[:-1])
                current_board = {}
                continue
            if line.startswith("    ") and ":" in stripped:
                key, raw_value = stripped.split(":", 1)
                current_board[key.strip()] = _parse_role_list(raw_value.strip())
                continue

        if section == "special_wolf_replace" and ":" in stripped:
            key, raw_value = stripped.split(":", 1)
            result.special_wolf_replace[int(key.strip())] = int(raw_value.strip())
            continue

        if section in {"special_wolf_pool", "neutral_role_pool"} and stripped.startswith("-"):
            role = _parse_role(stripped[1:].strip())
            if section == "special_wolf_pool":
                result.special_wolf_pool.append(role)
            else:
                result.neutral_role_pool.append(role)

    flush_board()
    return result


def _parse_role_list(raw_value: str) -> list[RoleType]:
    raw_value = raw_value.strip()
    if raw_value in {"[]", ""}:
        return []
    if not (raw_value.startswith("[") and raw_value.endswith("]")):
        raise ValueError(f"Unsupported role list format: {raw_value}")
    inner = raw_value[1:-1].strip()
    if not inner:
        return []
    return [_parse_role(part.strip()) for part in inner.split(",")]


def _parse_role(value: str) -> RoleType:
    try:
        return RoleType(value)
    except ValueError as exc:
        raise ValueError(f"Unknown role in role_config.yaml: {value}") from exc

