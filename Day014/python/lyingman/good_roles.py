"""好人阵营角色定义（神职+平民）"""
from .roles import RoleType, Camp
from .role_definitions import get_role_definition
from .game_state import Role


def get_prophet_role() -> Role:
    """预言家 - 每晚查验一人"""
    return get_role_definition(RoleType.PROPHET).create_role()


def get_witch_role() -> Role:
    """女巫 - 拥有解药和毒药"""
    return get_role_definition(RoleType.WITCH).create_role()


def get_hunter_role() -> Role:
    """猎人 - 死亡时可带走一人"""
    return get_role_definition(RoleType.HUNTER).create_role()


def get_idiot_role() -> Role:
    """白痴 - 被投票出局时翻牌免死"""
    return get_role_definition(RoleType.IDIOT).create_role()


def get_guardian_role() -> Role:
    """守卫 - 每晚守护一人"""
    return get_role_definition(RoleType.GUARDIAN).create_role()


def get_knight_role() -> Role:
    """骑士 - 可质疑玩家"""
    return get_role_definition(RoleType.KNIGHT).create_role()


def get_villager_role() -> Role:
    """平民 - 无特殊技能"""
    return get_role_definition(RoleType.VILLAGER).create_role()


# 角色创建函数映射
GOOD_ROLE_CREATORS = {
    RoleType.VILLAGER: get_villager_role,
    RoleType.PROPHET: get_prophet_role,
    RoleType.WITCH: get_witch_role,
    RoleType.HUNTER: get_hunter_role,
    RoleType.IDIOT: get_idiot_role,
    RoleType.GUARDIAN: get_guardian_role,
    RoleType.KNIGHT: get_knight_role,
}


def create_good_role(role_type: RoleType) -> Role:
    """创建好人阵营角色"""
    if role_type in GOOD_ROLE_CREATORS:
        return GOOD_ROLE_CREATORS[role_type]()
    raise ValueError(f"Unknown good role: {role_type}")
