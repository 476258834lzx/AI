"""角色技能与元数据定义。

This module is the human-readable role catalog used by product docs, tests and
future agent prompts.  Runtime rule checks live in ``lyingman.engine``; the data
here mirrors those role traits without importing any legacy LLM/game-state code.
"""
from __future__ import annotations

from dataclasses import dataclass

from .engine.models import Camp, ROLE_META, RoleType


@dataclass(frozen=True, slots=True)
class RoleDefinition:
    role_type: RoleType
    display_name: str
    description: str
    camp: Camp
    can_vote: bool = True
    can_be_sheriff: bool = True
    can_shoot_on_death: bool = False
    shoot_target_required: bool = False
    is_god: bool = False
    is_villager: bool = False
    is_wolf: bool = False
    can_self_destruct: bool = False
    night_immune: bool = False


_DESCRIPTIONS: dict[RoleType, str] = {
    RoleType.VILLAGER: "没有特殊能力的普通村民。",
    RoleType.PROPHET: "每晚查验一名玩家，获得好人或狼人结果。",
    RoleType.WITCH: "拥有一瓶解药和一瓶毒药。解药未使用时可知道刀口，用掉后不再知道刀口。",
    RoleType.HUNTER: "死亡时可选择开枪目标；被女巫毒死时不能开枪。",
    RoleType.IDIOT: "被投票出局时可翻牌免死，之后失去投票权。",
    RoleType.GUARDIAN: "每晚盲守一名玩家，不能连续两晚守同一人，全程不知道刀口。",
    RoleType.KNIGHT: "白天可质疑一名玩家，命中狼人则目标死亡，否则自己死亡。",
    RoleType.WEREWOLF: "每晚与狼人阵营商讨并刀杀一名玩家，白天可自爆。",
    RoleType.WOLF_KING: "狼人阵营，死亡时可带走一名玩家，白天可自爆。",
    RoleType.WHITE_WOLF_KING: "狼人阵营，白天可自爆并额外带走一名玩家。",
    RoleType.WOLF_BEAUTY: "每晚魅惑一名玩家，死亡时带走魅惑目标，白天可自爆。",
    RoleType.EVIL_KNIGHT: "狼人阵营，不能自爆，夜间免伤，不能自刀且不能被女巫毒死。",
    RoleType.CUPID: "第一夜连接两名恋人，根据链子类型改变阵营和胜利条件。",
    RoleType.WILD_CHILD: "第一夜选择偶像，阵营跟随偶像；偶像死亡后变为狼人阵营。",
    RoleType.FLUTIST: "每晚迷惑两名玩家；被迷惑玩家次日失去投票权，当所有其他存活玩家被迷惑时获胜。",
    RoleType.BOMBER: "被狼人杀害或被白天投票处决时引爆；若全场同日/同夜死亡则独立获胜。",
}


def _build_definition(role_type: RoleType) -> RoleDefinition:
    meta = ROLE_META[role_type]
    return RoleDefinition(
        role_type=role_type,
        display_name=meta.display_name,
        description=_DESCRIPTIONS[role_type],
        camp=meta.base_camp,
        can_be_sheriff=role_type != RoleType.IDIOT,
        can_shoot_on_death=meta.can_shoot_on_death,
        shoot_target_required=meta.can_shoot_on_death,
        is_god=meta.is_god,
        is_villager=meta.is_villager,
        is_wolf=meta.is_wolf,
        can_self_destruct=meta.can_self_destruct and role_type != RoleType.EVIL_KNIGHT,
        night_immune=meta.night_immune,
    )


ROLE_DEFINITIONS: dict[RoleType, RoleDefinition] = {
    role_type: _build_definition(role_type) for role_type in RoleType
}


def get_role_definition(role_type: RoleType) -> RoleDefinition:
    try:
        return ROLE_DEFINITIONS[role_type]
    except KeyError as exc:
        raise ValueError(f"Unknown role type: {role_type}") from exc


def create_role(role_type: RoleType) -> RoleDefinition:
    """Compatibility helper returning the role definition object."""
    return get_role_definition(role_type)


def get_all_role_types() -> list[RoleType]:
    return list(RoleType)


def get_role_types_by_camp(camp: Camp) -> list[RoleType]:
    return [role_type for role_type, definition in ROLE_DEFINITIONS.items() if definition.camp == camp]


def get_god_role_types() -> list[RoleType]:
    return [role_type for role_type, definition in ROLE_DEFINITIONS.items() if definition.is_god]


def get_wolf_role_types() -> set[RoleType]:
    return {role_type for role_type, definition in ROLE_DEFINITIONS.items() if definition.is_wolf}


def get_neutral_role_types() -> list[RoleType]:
    return get_role_types_by_camp(Camp.NEUTRAL)
