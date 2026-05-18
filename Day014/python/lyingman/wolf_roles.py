"""狼人阵营角色定义"""
from .roles import RoleType, Camp
from .role_definitions import get_role_definition
from .game_state import Role


def get_werewolf_role() -> Role:
    """狼人 - 每晚刀人"""
    return get_role_definition(RoleType.WEREWOLF).create_role()


def get_wolf_king_role() -> Role:
    """狼王 - 死亡带走一人"""
    return get_role_definition(RoleType.WOLF_KING).create_role()


def get_white_wolf_king_role() -> Role:
    """白狼王 - 自爆可带人"""
    return get_role_definition(RoleType.WHITE_WOLF_KING).create_role()


def get_wolf_beauty_role() -> Role:
    """狼美人 - 魅惑带人"""
    return get_role_definition(RoleType.WOLF_BEAUTY).create_role()


def get_evil_knight_role() -> Role:
    """恶灵骑士 - 免疫夜间伤害，被查验/毒杀会反伤"""
    return get_role_definition(RoleType.EVIL_KNIGHT).create_role()


# 角色创建函数映射
WOLF_ROLE_CREATORS = {
    RoleType.WEREWOLF: get_werewolf_role,
    RoleType.WOLF_KING: get_wolf_king_role,
    RoleType.WHITE_WOLF_KING: get_white_wolf_king_role,
    RoleType.WOLF_BEAUTY: get_wolf_beauty_role,
    RoleType.EVIL_KNIGHT: get_evil_knight_role,
}


def create_wolf_role(role_type: RoleType) -> Role:
    """创建狼人阵营角色"""
    if role_type in WOLF_ROLE_CREATORS:
        return WOLF_ROLE_CREATORS[role_type]()
    raise ValueError(f"Unknown wolf role: {role_type}")
