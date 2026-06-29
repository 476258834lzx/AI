"""Configurable public persona cards for AI players.

Personas affect only prompt wording and UI labels. They never change legal
actions, hidden-information visibility, death settlement, camps, or win checks.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any


DEFAULT_PERSONA_PATH = Path(__file__).resolve().parents[1] / "agent_personas.yaml"


@dataclass(frozen=True, slots=True)
class AgentPersona:
    key: str
    name: str
    speech_style: str
    risk: str = "中"
    bluff: str = "中"

    def to_public_dict(self) -> dict[str, str]:
        return {
            "key": self.key,
            "name": self.name,
            "speech_style": self.speech_style,
            "risk": self.risk,
            "bluff": self.bluff,
        }


_FALLBACK_PERSONAS = {
    "calm_analyst": AgentPersona("calm_analyst", "冷静分析型", "逻辑清晰，少情绪，多票型和发言对比", "低", "中"),
    "aggressive_leader": AgentPersona("aggressive_leader", "强势带队型", "直接点名、强压焦点、喜欢归票", "高", "高"),
    "cautious_survivor": AgentPersona("cautious_survivor", "谨慎生存型", "留余地，不轻易站死边，优先降低自身存在感", "低", "中"),
    "emotional_actor": AgentPersona("emotional_actor", "情绪表演型", "语气自然，有身份伪装和临场感", "中", "高"),
}


@lru_cache(maxsize=4)
def load_personas(path: str | Path | None = None) -> dict[str, AgentPersona]:
    source = Path(path or DEFAULT_PERSONA_PATH)
    if not source.exists():
        return dict(_FALLBACK_PERSONAS)
    try:
        import yaml

        payload: Any = yaml.safe_load(source.read_text(encoding="utf-8")) or {}
    except Exception:
        return dict(_FALLBACK_PERSONAS)

    rows = payload.get("personas", payload) if isinstance(payload, dict) else {}
    personas: dict[str, AgentPersona] = {}
    if isinstance(rows, dict):
        for key, value in rows.items():
            if not isinstance(value, dict):
                continue
            name = str(value.get("name") or key)
            speech_style = str(value.get("speech_style") or "自然发言，按公开信息推进。")
            personas[str(key)] = AgentPersona(
                key=str(key),
                name=name,
                speech_style=speech_style,
                risk=str(value.get("risk") or "中"),
                bluff=str(value.get("bluff") or "中"),
            )
    return personas or dict(_FALLBACK_PERSONAS)


def persona_for_player(player_id: int, path: str | Path | None = None) -> AgentPersona:
    personas = list(load_personas(path).values())
    if not personas:
        personas = list(_FALLBACK_PERSONAS.values())
    return personas[player_id % len(personas)]


__all__ = ["AgentPersona", "DEFAULT_PERSONA_PATH", "load_personas", "persona_for_player"]
