"""
角色策略接口定义
定义不同角色的行为策略
"""
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, List, Dict, Any, Optional
from dataclasses import dataclass
from enum import Enum

if TYPE_CHECKING:
    from lying_man.game_state import GameState


class RoleType(Enum):
    """角色类型"""
    WEREWOLF = "werewolf"
    VILLAGER = "villager"
    PROPHET = "prophet"  # 预言家
    WITCH = "witch"      # 女巫
    GUARDIAN = "guardian"  # 守卫
    HUNTER = "hunter"    # 猎人
    IDIOT = "idiot"      # 白痴
    CUPID = "cupid"      # 丘比特
    FLUTIST = "flutist"  # 吹笛人
    THIEF = "thief"      # 盗贼
    WHITE_WOLF = "white_wolf"  # 白狼王


@dataclass
class GameContext:
    """游戏上下文"""
    game_state: 'GameState'
    player_id: int
    current_day: int
    is_night: bool
    available_actions: List[str]


@dataclass
class Action:
    """角色动作"""
    action_type: str  # vote, protect, kill, heal, poison, check, speak, explode
    target_id: Optional[int] = None
    content: str = ""
    confidence: float = 0.0


class RoleStrategy(ABC):
    """角色策略基类"""

    def __init__(self, role_type: RoleType):
        self.role_type = role_type

    @abstractmethod
    async def decide_action(self, ctx: GameContext) -> Action:
        """决定动作"""
        pass

    @abstractmethod
    def get_system_prompt(self) -> str:
        """获取系统提示词"""
        pass

    @abstractmethod
    def get_role_prompt(self, ctx: GameContext) -> str:
        """获取角色特定提示词"""
        pass


class WolfStrategy(RoleStrategy):
    """狼人策略"""

    def __init__(self):
        super().__init__(RoleType.WEREWOLF)

    async def decide_action(self, ctx: GameContext) -> Action:
        return Action(action_type="discuss")

    def get_system_prompt(self) -> str:
        return "你是狼人杀游戏中的狼人。你的身份是狼人，需要隐藏身份并消灭所有好人。"

    def get_role_prompt(self, ctx: GameContext) -> str:
        return f"当前是第{ctx.current_day}天{'夜晚' if ctx.is_night else '白天'}"


class VillagerStrategy(RoleStrategy):
    """好人策略"""

    def __init__(self):
        super().__init__(RoleType.VILLAGER)

    async def decide_action(self, ctx: GameContext) -> Action:
        return Action(action_type="speak")

    def get_system_prompt(self) -> str:
        return "你是狼人杀游戏中的村民。你是好人阵营，需要找出狼人并投出他们。"

    def get_role_prompt(self, ctx: GameContext) -> str:
        return f"当前是第{ctx.current_day}天{'夜晚' if ctx.is_night else '白天'}"


class ProphetStrategy(RoleStrategy):
    """预言家策略"""

    def __init__(self):
        super().__init__(RoleType.PROPHET)

    async def decide_action(self, ctx: GameContext) -> Action:
        return Action(action_type="check")

    def get_system_prompt(self) -> str:
        return "你是狼人杀游戏中的预言家。每晚你可以查验一名玩家的身份。"

    def get_role_prompt(self, ctx: GameContext) -> str:
        return f"当前是第{ctx.current_day}天{'夜晚' if ctx.is_night else '白天'}"


class StrategyFactory:
    """策略工厂"""

    _strategies: Dict[RoleType, type] = {
        RoleType.WEREWOLF: WolfStrategy,
        RoleType.VILLAGER: VillagerStrategy,
        RoleType.PROPHET: ProphetStrategy,
    }

    @classmethod
    def create(cls, role_type: RoleType) -> RoleStrategy:
        strategy_class = cls._strategies.get(role_type, VillagerStrategy)
        return strategy_class()

    @classmethod
    def register(cls, role_type: RoleType, strategy_class: type):
        cls._strategies[role_type] = strategy_class
