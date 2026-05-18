"""状态机模块"""
from typing import Optional, Callable, Dict, Any
from enum import Enum
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)


class GameState(Enum):
    """游戏状态枚举"""
    NOT_STARTED = "not_started"
    INITIALIZING = "initializing"
    NIGHT_PHASE = "night_phase"
    DAY_PHASE = "day_phase"
    SHERIFF_ELECTION = "sheriff_election"
    VOTING = "voting"
    GAME_OVER = "game_over"


class PhaseTransition:
    """阶段转换定义"""

    def __init__(self, from_state: GameState, to_state: GameState,
                 condition: Callable[['GameStateMachine'], bool] = None,
                 action: Callable[['GameStateMachine'], None] = None):
        self.from_state = from_state
        self.to_state = to_state
        self.condition = condition or (lambda _: True)
        self.action = action


class GameStateMachine:
    """游戏状态机"""

    def __init__(self):
        self.current_state: GameState = GameState.NOT_STARTED
        self.previous_state: Optional[GameState] = None
        self.transitions: Dict[GameState, list[PhaseTransition]] = {}
        self.state_data: Dict[str, Any] = {}
        self._register_default_transitions()

    def _register_default_transitions(self):
        """注册默认转换"""
        # 游戏开始
        self.add_transition(
            GameState.NOT_STARTED,
            GameState.INITIALIZING,
            condition=lambda sm: True,
            action=lambda sm: logger.info("游戏初始化中...")
        )

        # 初始化完成进入夜晚
        self.add_transition(
            GameState.INITIALIZING,
            GameState.NIGHT_PHASE,
            condition=lambda sm: True,
            action=lambda sm: logger.info("进入第一晚")
        )

        # 夜晚 -> 白天
        self.add_transition(
            GameState.NIGHT_PHASE,
            GameState.DAY_PHASE,
            condition=lambda sm: True,
            action=lambda sm: logger.info("天亮了")
        )

        # 白天 -> 警长竞选(第一天)
        self.add_transition(
            GameState.DAY_PHASE,
            GameState.SHERIFF_ELECTION,
            condition=lambda sm: sm.state_data.get("is_first_day", False),
            action=lambda sm: logger.info("警长竞选阶段")
        )

        # 白天 -> 投票
        self.add_transition(
            GameState.DAY_PHASE,
            GameState.VOTING,
            condition=lambda sm: not sm.state_data.get("is_first_day", False),
            action=lambda sm: logger.info("投票阶段")
        )

        # 投票 -> 夜晚
        self.add_transition(
            GameState.VOTING,
            GameState.NIGHT_PHASE,
            condition=lambda sm: True,
            action=lambda sm: logger.info("进入夜晚")
        )

        # 警长竞选 -> 白天
        self.add_transition(
            GameState.SHERIFF_ELECTION,
            GameState.DAY_PHASE,
            condition=lambda sm: True,
            action=lambda sm: logger.info("警长竞选结束")
        )

    def add_transition(self, from_state: GameState, to_state: GameState,
                       condition: Callable[['GameStateMachine'], bool] = None,
                       action: Callable[['GameStateMachine'], None] = None):
        """添加转换规则"""
        transition = PhaseTransition(from_state, to_state, condition, action)
        if from_state not in self.transitions:
            self.transitions[from_state] = []
        self.transitions[from_state].append(transition)

    def can_transition(self, target_state: GameState) -> bool:
        """检查是否可以转换到目标状态"""
        if self.current_state not in self.transitions:
            return False

        for transition in self.transitions[self.current_state]:
            if transition.to_state == target_state:
                if transition.condition(self):
                    return True
        return False

    def transition(self, target_state: GameState) -> bool:
        """执行状态转换"""
        if not self.can_transition(target_state):
            logger.warning(f"无法从 {self.current_state.value} 转换到 {target_state.value}")
            return False

        for transition in self.transitions.get(self.current_state, []):
            if transition.to_state == target_state:
                if transition.condition(self):
                    self.previous_state = self.current_state
                    self.current_state = target_state

                    if transition.action:
                        transition.action(self)

                    logger.info(f"状态转换: {self.previous_state.value} -> {self.current_state.value}")
                    return True

        return False

    def force_set_state(self, state: GameState):
        """强制设置状态（不检查转换规则）"""
        self.previous_state = self.current_state
        self.current_state = state
        logger.info(f"强制状态设置: {self.previous_state.value if self.previous_state else 'None'} -> {state.value}")

    def is_in_state(self, state: GameState) -> bool:
        """检查当前是否处于指定状态"""
        return self.current_state == state

    def is_in_any_state(self, states: list[GameState]) -> bool:
        """检查当前是否处于任意指定状态"""
        return self.current_state in states

    def get_available_transitions(self) -> list[GameState]:
        """获取可用的转换目标状态"""
        if self.current_state not in self.transitions:
            return []

        available = []
        for transition in self.transitions[self.current_state]:
            if transition.condition(self):
                available.append(transition.to_state)
        return available


@dataclass
class PhaseContext:
    """阶段上下文"""
    state_machine: GameStateMachine
    day: int = 1
    round_in_day: int = 0
    night_subphase: Optional[str] = None

    def next_night_subphase(self) -> Optional[str]:
        """获取下一个夜晚子阶段"""
        phases = ["wolf_discuss", "wolf_kill", "seer_check", "witch_heal",
                  "witch_poison", "guardian_protect", "hunter_choice"]
        if self.night_subphase is None:
            return phases[0]
        try:
            idx = phases.index(self.night_subphase)
            return phases[idx + 1] if idx + 1 < len(phases) else None
        except ValueError:
            return None


class StateValidator:
    """状态验证器"""

    @staticmethod
    def validate_transition(from_state: GameState, to_state: GameState) -> tuple[bool, str]:
        """验证转换是否合法"""
        # 定义合法转换规则
        valid_transitions = {
            GameState.NOT_STARTED: [GameState.INITIALIZING],
            GameState.INITIALIZING: [GameState.NIGHT_PHASE],
            GameState.NIGHT_PHASE: [GameState.DAY_PHASE],
            GameState.DAY_PHASE: [GameState.SHERIFF_ELECTION, GameState.VOTING],
            GameState.SHERIFF_ELECTION: [GameState.DAY_PHASE],
            GameState.VOTING: [GameState.NIGHT_PHASE, GameState.GAME_OVER],
            GameState.GAME_OVER: [],
        }

        if to_state in valid_transitions.get(from_state, []):
            return True, "合法转换"
        return False, f"非法转换: {from_state.value} -> {to_state.value}"
