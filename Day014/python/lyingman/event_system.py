"""简化的事件驱动系统 - 只保留发言相关事件"""
import logging
from typing import Callable, Dict, List, Any
from dataclasses import dataclass, field
from enum import Enum
import threading

logger = logging.getLogger(__name__)


class EventType(Enum):
    """游戏事件类型（只保留发言相关）"""
    # 发言事件（白天多agent并行架构）
    SPEECH_START = "speech_start"           # 发言开始
    SPEECH_CHUNK = "speech_chunk"           # 发言片段（流式输出）
    SPEECH_COMPLETE = "spepeech_complete"    # 发言完成
    SPEECH_INTERRUPT = "speech_interrupt"    # 发言中断
    WOLF_THREAT_ASSESSMENT = "wolf_threat_assessment"  # 狼人威胁评估
    EXPLODE_COMMAND = "explode_command"      # 自爆指令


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
                        logger.error(f"事件处理错误: {e}")

            # 调用全局订阅者
            for callback in self._global_subscribers:
                try:
                    callback(event)
                except Exception as e:
                    logger.error(f"全局事件处理错误: {e}")

    def get_history(self, event_type: EventType = None, limit: int = 100) -> List[GameEvent]:
        """获取事件历史"""
        if event_type:
            return [e for e in self._event_history if e.event_type == event_type][-limit:]
        return self._event_history[-limit:]

    def clear_history(self):
        """清空历史"""
        self._event_history.clear()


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
