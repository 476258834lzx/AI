"""角色定义 - 统一的角色元数据中心"""
from dataclasses import dataclass
from typing import Optional, TYPE_CHECKING
from .roles import RoleType, Camp

if TYPE_CHECKING:
    from .game_state import Role


@dataclass
class RoleDefinition:
    """角色定义元数据"""
    role_type: RoleType
    display_name: str
    description: str
    camp: Camp
    can_vote: bool = True
    can_be_sheriff: bool = True
    can_shoot_on_death: bool = False
    shoot_target_required: bool = False
    is_god: bool = False  # 神职标记

    def create_role(self) -> 'Role':
        """从定义创建 Role 实例"""
        from .game_state import Role
        return Role(
            name=self.display_name,
            description=self.description,
            camp=self.camp,
            role_type=self.role_type,
            can_vote=self.can_vote,
            can_be_sheriff=self.can_be_sheriff,
            can_shoot_on_death=self.can_shoot_on_death,
            shoot_target_required=self.shoot_target_required,
        )


# ===== 角色定义注册表 =====
ROLE_DEFINITIONS: dict[RoleType, RoleDefinition] = {

    # ===== 好人阵营 - 平民 =====
    RoleType.VILLAGER: RoleDefinition(
        role_type=RoleType.VILLAGER,
        display_name="平民",
        description="没有任何特殊能力的普通村民。",
        camp=Camp.GOOD,
        is_god=False,
    ),

    # ===== 好人阵营 - 神职 =====
    RoleType.PROPHET: RoleDefinition(
        role_type=RoleType.PROPHET,
        display_name="预言家",
        description="每晚可以查验一名玩家的身份，查验结果是好人或狼人。",
        camp=Camp.GOOD,
        can_be_sheriff=True,
        is_god=True,
    ),

    RoleType.WITCH: RoleDefinition(
        role_type=RoleType.WITCH,
        display_name="女巫",
        description="拥有一瓶解药和一瓶毒药。解药可以救人，毒药可以杀人。不能同晚使用。",
        camp=Camp.GOOD,
        can_be_sheriff=True,
        is_god=True,
    ),

    RoleType.HUNTER: RoleDefinition(
        role_type=RoleType.HUNTER,
        display_name="猎人",
        description="死亡时可以开枪带走一名玩家，但如果被女巫毒死则不能开枪。",
        camp=Camp.GOOD,
        can_be_sheriff=True,
        can_shoot_on_death=True,
        shoot_target_required=True,
        is_god=True,
    ),

    RoleType.GUARDIAN: RoleDefinition(
        role_type=RoleType.GUARDIAN,
        display_name="守卫",
        description="每晚可以守护一名玩家，被守护者免疫狼刀。不能连续两晚守护同一人。",
        camp=Camp.GOOD,
        can_be_sheriff=True,
        is_god=True,
    ),

    RoleType.IDIOT: RoleDefinition(
        role_type=RoleType.IDIOT,
        display_name="白痴",
        description="被投票出局时可以翻牌免死，继续存活但失去投票权。",
        camp=Camp.GOOD,
        can_be_sheriff=False,  # 白痴不能当警长
        is_god=True,
    ),

    RoleType.KNIGHT: RoleDefinition(
        role_type=RoleType.KNIGHT,
        display_name="骑士",
        description="白天可以质疑一名玩家。如果目标是狼人，狼人立即死亡；如果不是，骑士自己死亡。",
        camp=Camp.GOOD,
        can_be_sheriff=True,
        is_god=True,
    ),

    # ===== 狼人阵营 =====
    RoleType.WEREWOLF: RoleDefinition(
        role_type=RoleType.WEREWOLF,
        display_name="狼人",
        description="每晚可以与其他狼人一起选择刀杀一名玩家。",
        camp=Camp.WOLF,
    ),

    RoleType.WOLF_KING: RoleDefinition(
        role_type=RoleType.WOLF_KING,
        display_name="狼王",
        description="死亡时可以开枪带走一名玩家。被投票出局时无法发动技能。",
        camp=Camp.WOLF,
        can_shoot_on_death=True,
        shoot_target_required=True,
    ),

    RoleType.WHITE_WOLF_KING: RoleDefinition(
        role_type=RoleType.WHITE_WOLF_KING,
        display_name="白狼王",
        description="白天可以自爆带走一名玩家，自爆后直接进入黑夜。",
        camp=Camp.WOLF,
    ),

    RoleType.WOLF_BEAUTY: RoleDefinition(
        role_type=RoleType.WOLF_BEAUTY,
        display_name="狼美人",
        description="每晚可以魅惑一名玩家。死亡时自动带走被魅惑的玩家。",
        camp=Camp.WOLF,
    ),

    RoleType.EVIL_KNIGHT: RoleDefinition(
        role_type=RoleType.EVIL_KNIGHT,
        display_name="恶灵骑士",
        description="免疫夜间伤害。预言家查验后次日死亡，被女巫毒杀时女巫死亡。",
        camp=Camp.WOLF,
    ),

    # ===== 中立阵营 =====
    RoleType.CUPID: RoleDefinition(
        role_type=RoleType.CUPID,
        display_name="丘比特",
        description="第一晚可以指定两名玩家成为情侣。情侣一方死亡，另一方殉情。如果情侣是人和狼，则成为第三方。",
        camp=Camp.NEUTRAL,
    ),

    RoleType.WILD_CHILD: RoleDefinition(
        role_type=RoleType.WILD_CHILD,
        display_name="野孩子",
        description="第一晚选择一个偶像，之后跟随偶像的阵营。如果偶像死亡，野孩子变为狼人阵营。",
        camp=Camp.NEUTRAL,
    ),

    RoleType.FLUTIST: RoleDefinition(
        role_type=RoleType.FLUTIST,
        display_name="吹笛人",
        description="每晚可以迷惑两名玩家。被迷惑的玩家失去投票权。全部存活玩家被迷惑时吹笛人获胜。",
        camp=Camp.NEUTRAL,
    ),

    RoleType.FOX: RoleDefinition(
        role_type=RoleType.FOX,
        display_name="狐狸",
        description="每晚可以查验3个相邻位置的玩家。如果其中有狼人，则失去技能；如果没有，狐狸免疫狼刀。",
        camp=Camp.NEUTRAL,
    ),

    RoleType.BEAR: RoleDefinition(
        role_type=RoleType.BEAR,
        display_name="熊",
        description="如果熊的相邻位置有狼人存活，法官会在白天宣布熊咆哮了。熊死亡后不再咆哮。",
        camp=Camp.NEUTRAL,
    ),

    RoleType.BLOOD_MOON: RoleDefinition(
        role_type=RoleType.BLOOD_MOON,
        display_name="血月使徒",
        description="死亡时，如果场上狼人全部死亡，血月使徒复活并获胜。",
        camp=Camp.NEUTRAL,
    ),
}


def get_role_definition(role_type: RoleType) -> RoleDefinition:
    """获取角色定义"""
    if role_type not in ROLE_DEFINITIONS:
        raise ValueError(f"Unknown role type: {role_type}")
    return ROLE_DEFINITIONS[role_type]


def create_role(role_type: RoleType) -> 'Role':
    """统一角色创建入口"""
    return get_role_definition(role_type).create_role()


def get_all_role_types() -> list[RoleType]:
    """获取所有角色类型"""
    return list(RoleType)


def get_role_types_by_camp(camp: Camp) -> list[RoleType]:
    """按阵营获取角色类型"""
    return [rt for rt, def_ in ROLE_DEFINITIONS.items() if def_.camp == camp]


def get_god_role_types() -> list[RoleType]:
    """获取神职角色类型"""
    return [rt for rt, def_ in ROLE_DEFINITIONS.items() if def_.is_god]


def get_wolf_role_types() -> set[RoleType]:
    """获取狼人角色类型集合"""
    return {
        RoleType.WEREWOLF,
        RoleType.WOLF_KING,
        RoleType.WHITE_WOLF_KING,
        RoleType.WOLF_BEAUTY,
        RoleType.EVIL_KNIGHT,
    }


def get_neutral_role_types() -> list[RoleType]:
    """获取中立角色类型"""
    return [rt for rt, def_ in ROLE_DEFINITIONS.items() if def_.camp == Camp.NEUTRAL]
