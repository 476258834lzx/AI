"""事件驱动系统"""
import logging
from typing import Callable, Dict, List, Any, Set
from dataclasses import dataclass, field
from enum import Enum
import threading

logger = logging.getLogger(__name__)


class EventType(Enum):
    """游戏事件类型"""
    # 玩家事件
    PLAYER_DEATH = "player_death"
    PLAYER_REVIVE = "player_revive"
    PLAYER_VOTE = "player_vote"

    # 角色技能事件
    SKILL_USED = "skill_used"
    SKILL_TARGET = "skill_target"

    # 夜晚事件
    NIGHT_START = "night_start"
    NIGHT_END = "night_end"
    DAY_START = "day_start"
    DAY_END = "day_end"

    # 游戏状态事件
    GAME_START = "game_start"
    GAME_END = "game_end"
    PHASE_CHANGE = "phase_change"

    # 特殊角色事件
    CUPID_LINK = "cupid_link"
    LOVE_DEATH = "love_death"
    WILD_CHILD_CONVERT = "wild_child_convert"
    FLUTIST_CHARM = "flutist_charm"
    HUNTER_SHOOT = "hunter_shoot"
    EVIL_KNIGHT_RETALIATE = "evil_knight_retaliate"

    # LLM事件
    LLM_CALL_START = "llm_call_start"
    LLM_CALL_END = "llm_call_end"
    LLM_CALL_ERROR = "llm_call_error"


@dataclass
class GameEvent:
    """游戏事件"""
    event_type: EventType
    source_id: int  # 事件来源玩家ID
    target_id: int = -1  # 事件目标玩家ID
    data: Dict[str, Any] = field(default_factory=dict)
    timestamp: float = 0.0

    def __post_init__(self):
        import time
        if self.timestamp == 0.0:
            self.timestamp = time.time()


class EventBus:
    """事件总线 - 单例模式"""

    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        self._initialized = True

        self._subscribers: Dict[EventType, List[Callable]] = {}
        self._global_subscribers: List[Callable] = []
        self._event_history: List[GameEvent] = []
        self._sub_lock = threading.Lock()

    def subscribe(self, event_type: EventType, callback: Callable[[GameEvent], None]):
        """订阅事件"""
        with self._sub_lock:
            if event_type not in self._subscribers:
                self._subscribers[event_type] = []
            if callback not in self._subscribers[event_type]:
                self._subscribers[event_type].append(callback)

    def subscribe_global(self, callback: Callable[[GameEvent], None]):
        """订阅所有事件"""
        with self._sub_lock:
            if callback not in self._global_subscribers:
                self._global_subscribers.append(callback)

    def unsubscribe(self, event_type: EventType, callback: Callable[[GameEvent], None]):
        """取消订阅"""
        with self._sub_lock:
            if event_type in self._subscribers:
                if callback in self._subscribers[event_type]:
                    self._subscribers[event_type].remove(callback)

    def publish(self, event: GameEvent):
        """发布事件"""
        with self._sub_lock:
            # 添加到历史
            self._event_history.append(event)

            # 调用类型特定订阅者
            if event.event_type in self._subscribers:
                for callback in self._subscribers[event.event_type]:
                    try:
                        callback(event)
                    except Exception as e:
                        logger.error(f"事件处理错误 [{event.event_type.value}]: {e}", exc_info=True)

            # 调用全局订阅者
            for callback in self._global_subscribers:
                try:
                    callback(event)
                except Exception as e:
                    logger.error(f"全局事件处理错误 [{event.event_type.value}]: {e}", exc_info=True)

    def get_history(self, event_type: EventType = None, limit: int = 100) -> List[GameEvent]:
        """获取事件历史"""
        if event_type:
            return [e for e in self._event_history if e.event_type == event_type][-limit:]
        return self._event_history[-limit:]

    def clear_history(self):
        """清空历史"""
        self._event_history.clear()


class EventLogger:
    """事件日志记录器"""

    def __init__(self, event_bus: EventBus):
        self.event_bus = event_bus
        self._log: List[str] = []

        # 订阅所有事件
        self.event_bus.subscribe_global(self._on_event)

    def _on_event(self, event: GameEvent):
        """记录事件"""
        import time
        timestamp = time.strftime("%H:%M:%S", time.localtime(event.timestamp))
        msg = f"[{timestamp}] {event.event_type.value}"

        if event.target_id >= 0:
            msg += f" | 目标: {event.target_id}"

        if event.data:
            msg += f" | 数据: {event.data}"

        self._log.append(msg)

        # 保留最近1000条
        if len(self._log) > 1000:
            self._log = self._log[-1000:]

    def get_log(self) -> List[str]:
        """获取日志"""
        return self._log.copy()


# 全局事件总线实例
event_bus = EventBus()


def emit(event_type: EventType, source_id: int, target_id: int = -1, **data):
    """便捷的发布事件函数"""
    event = GameEvent(
        event_type=event_type,
        source_id=source_id,
        target_id=target_id,
        data=data
    )
    event_bus.publish(event)
