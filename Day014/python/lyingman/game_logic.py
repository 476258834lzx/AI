"""游戏业务逻辑 - 分离 GameState 的业务判断"""
from typing import Optional, TYPE_CHECKING
from .roles import Camp, RoleType, WOLF_ROLE_TYPES, GOOD_ROLE_TYPES

if TYPE_CHECKING:
    from .game_state import GameState, Player


class GameLogic:
    """游戏业务逻辑"""

    def __init__(self, game_state: 'GameState'):
        self.game_state = game_state

    # ===== 阵营判断 =====

    def is_wolf_role(self, role_type: Optional[RoleType]) -> bool:
        """检查是否为狼人角色"""
        return role_type in WOLF_ROLE_TYPES if role_type else False

    def is_good_role(self, role_type: Optional[RoleType]) -> bool:
        """检查是否为好人角色"""
        return role_type in GOOD_ROLE_TYPES if role_type else False

    def get_role_camp(self, player: 'Player') -> Camp:
        """获取玩家角色阵营"""
        if not player.role:
            return Camp.GOOD
        return player.role.camp

    # ===== 存活玩家 =====

    def get_alive_players(self) -> list['Player']:
        """获取存活玩家"""
        return [p for p in self.game_state.players.values() if p.is_alive()]

    def get_alive_wolves(self) -> list['Player']:
        """获取存活狼人"""
        return [p for p in self.get_alive_players()
                if p.role and self.is_wolf_role(p.role.role_type)]

    def get_alive_goods(self) -> list['Player']:
        """获取存活好人"""
        return [p for p in self.get_alive_players()
                if p.role and p.role.camp == Camp.GOOD]

    def get_alive_gods(self) -> list['Player']:
        """获取存活神职"""
        return [p for p in self.get_alive_players()
                if p.role and p.role.is_god()]

    def get_alive_villagers(self) -> list['Player']:
        """获取存活平民"""
        return [p for p in self.get_alive_players()
                if p.role and p.role.role_type == RoleType.VILLAGER]

    # ===== 情侣相关 =====
    # 注意：get_lover, is_lover 等方法委托给 GameState，避免重复代码

    def get_love_type(self, player_id: int) -> Optional[str]:
        """获取情侣类型（人人链/狼狼链/人狼链）- 委托给 GameState"""
        return self.game_state.get_love_type(player_id)

    def is_couple_wolf_human(self) -> bool:
        """检查是否有人狼链情侣"""
        return self.game_state.is_couple_wolf_human()

    def is_love_chain_alone(self) -> bool:
        """检查情侣（人狼链）是否存活到最后 - 委托给 GameState"""
        return self.game_state.is_love_chain_alone()

    # ===== 胜负判定 =====

    def check_win_condition(self) -> Optional[str]:
        """
        检查胜负条件

        Returns:
            "good": 好人获胜
            "wolf": 狼人获胜
            "neutral": 中立获胜（情侣第三方）
            None: 游戏继续
        """
        wolves = self.get_alive_wolves()
        goods = self.get_alive_goods()
        alive_players = self.get_alive_players()
        total_alive = len(alive_players)

        if total_alive == 0:
            return "wolf"

        # 中立角色获胜判定

        # 1. 情侣第三方获胜判定（人狼链）
        if self.is_love_chain_alone():
            return "neutral"

        # 2. 吹笛人获胜判定
        if self.game_state.flutist_id is not None:
            flutist = self.game_state.players.get(self.game_state.flutist_id)
            if flutist and flutist.is_alive():
                cursed_alive = [p for p in alive_players
                               if self.game_state.is_cursed(p.id)]
                if len(cursed_alive) == total_alive:
                    return "neutral"

        # 好人获胜条件
        if len(wolves) == 0:
            return "good"

        # 狼人获胜条件
        if len(goods) == 0:
            return "wolf"

        return None

    # ===== 野孩子转换 =====

    def is_wild_child_converted(self) -> bool:
        """野孩子是否已转换阵营"""
        if self.game_state.wild_child_idol is None or self.game_state.wild_child_id is None:
            return False

        idol = self.game_state.players.get(self.game_state.wild_child_idol)
        return idol is not None and not idol.is_alive()

    # ===== 吹笛人迷惑 =====

    def is_cursed(self, player_id: int) -> bool:
        """检查玩家是否被吹笛人迷惑"""
        return player_id in self.game_state.flutist_charmed_ids
