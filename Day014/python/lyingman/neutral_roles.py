"""中立阵营角色定义"""
from .roles import RoleType, Camp
from .role_definitions import get_role_definition
from .game_state import Role


def get_cupid_role() -> Role:
    """丘比特 - 指定情侣"""
    return get_role_definition(RoleType.CUPID).create_role()


def get_wild_child_role() -> Role:
    """野孩子 - 选偶像"""
    return get_role_definition(RoleType.WILD_CHILD).create_role()


def get_flutist_role() -> Role:
    """吹笛人 - 迷惑玩家"""
    return get_role_definition(RoleType.FLUTIST).create_role()


def get_fox_role() -> Role:
    """狐狸 - 查验3连坐"""
    return get_role_definition(RoleType.FOX).create_role()


def get_bear_role() -> Role:
    """熊 - 相邻有狼则咆哮"""
    return get_role_definition(RoleType.BEAR).create_role()


def get_blood_moon_role() -> Role:
    """血月使徒 - 狼人全死则血月获胜"""
    return get_role_definition(RoleType.BLOOD_MOON).create_role()


# 角色创建函数映射
NEUTRAL_ROLE_CREATORS = {
    RoleType.CUPID: get_cupid_role,
    RoleType.WILD_CHILD: get_wild_child_role,
    RoleType.FLUTIST: get_flutist_role,
    RoleType.FOX: get_fox_role,
    RoleType.BEAR: get_bear_role,
    RoleType.BLOOD_MOON: get_blood_moon_role,
}


def create_neutral_role(role_type: RoleType) -> Role:
    """创建中立阵营角色"""
    if role_type in NEUTRAL_ROLE_CREATORS:
        return NEUTRAL_ROLE_CREATORS[role_type]()
    raise ValueError(f"Unknown neutral role: {role_type}")
