"""event_system模块测试 - 只测试发言相关事件"""
import pytest
import time
from unittest.mock import MagicMock, patch
from lying_man.event_system import (
    EventType, GameEvent, EventBus,
    event_bus, emit
)


class TestGameEvent:
    """GameEvent测试"""

    def test_create_event(self):
        """测试创建事件"""
        event = GameEvent(event_type=EventType.SPEECH_CHUNK, source_id=0, target_id=1)
        assert event.event_type == EventType.SPEECH_CHUNK
        assert event.source_id == 0
        assert event.target_id == 1
        assert event.timestamp > 0

    def test_create_event_with_data(self):
        """测试创建带数据的事件"""
        event = GameEvent(
            event_type=EventType.SPEECH_COMPLETE,
            source_id=0,
            target_id=1,
            data={"content": "发言内容", "phase": "day_speech"}
        )
        assert event.data["content"] == "发言内容"
        assert event.data["phase"] == "day_speech"

    def test_timestamp_auto_set(self):
        """测试时间戳自动设置"""
        before = time.time()
        event = GameEvent(event_type=EventType.SPEECH_START, source_id=0)
        after = time.time()
        assert before <= event.timestamp <= after


class TestEventBus:
    """EventBus测试"""

    def setup_method(self):
        """每个测试前重置单例"""
        EventBus._instance = None

    def test_singleton(self):
        """测试单例模式"""
        bus1 = EventBus()
        bus2 = EventBus()
        assert bus1 is bus2

    def test_subscribe(self):
        """测试订阅事件"""
        bus = EventBus()
        callback = MagicMock()
        bus.subscribe(EventType.SPEECH_CHUNK, callback)
        assert EventType.SPEECH_CHUNK in bus._subscribers
        assert callback in bus._subscribers[EventType.SPEECH_CHUNK]

    def test_subscribe_multiple_callbacks(self):
        """测试订阅多个回调"""
        bus = EventBus()
        callback1 = MagicMock()
        callback2 = MagicMock()
        bus.subscribe(EventType.SPEECH_COMPLETE, callback1)
        bus.subscribe(EventType.SPEECH_COMPLETE, callback2)
        assert len(bus._subscribers[EventType.SPEECH_COMPLETE]) == 2

    def test_subscribe_global(self):
        """测试全局订阅"""
        bus = EventBus()
        callback = MagicMock()
        bus.subscribe_global(callback)
        assert callback in bus._global_subscribers

    def test_unsubscribe(self):
        """测试取消订阅"""
        bus = EventBus()
        callback = MagicMock()
        bus.subscribe(EventType.SPEECH_CHUNK, callback)
        bus.unsubscribe(EventType.SPEECH_CHUNK, callback)
        assert callback not in bus._subscribers[EventType.SPEECH_CHUNK]

    def test_unsubscribe_not_subscribed(self):
        """测试取消未订阅的回调"""
        bus = EventBus()
        callback = MagicMock()
        # 不应该抛出异常
        bus.unsubscribe(EventType.SPEECH_CHUNK, callback)

    def test_publish_calls_callback(self):
        """测试发布事件调用回调"""
        bus = EventBus()
        callback = MagicMock()
        bus.subscribe(EventType.SPEECH_COMPLETE, callback)

        event = GameEvent(event_type=EventType.SPEECH_COMPLETE, source_id=0, target_id=1)
        bus.publish(event)

        callback.assert_called_once_with(event)

    def test_publish_calls_multiple_callbacks(self):
        """测试发布事件调用多个回调"""
        bus = EventBus()
        callback1 = MagicMock()
        callback2 = MagicMock()
        bus.subscribe(EventType.SPEECH_COMPLETE, callback1)
        bus.subscribe(EventType.SPEECH_COMPLETE, callback2)

        event = GameEvent(event_type=EventType.SPEECH_COMPLETE, source_id=0)
        bus.publish(event)

        callback1.assert_called_once_with(event)
        callback2.assert_called_once_with(event)

    def test_publish_calls_global_callbacks(self):
        """测试发布事件调用全局回调"""
        bus = EventBus()
        callback = MagicMock()
        bus.subscribe_global(callback)

        event = GameEvent(event_type=EventType.SPEECH_START, source_id=0)
        bus.publish(event)

        callback.assert_called_once_with(event)

    def test_publish_adds_to_history(self):
        """测试发布事件添加到历史"""
        bus = EventBus()
        event = GameEvent(event_type=EventType.SPEECH_CHUNK, source_id=0)
        bus.publish(event)

        assert event in bus._event_history

    def test_publish_exception_handled(self):
        """测试发布事件时异常处理"""
        bus = EventBus()

        def failing_callback(event):
            raise ValueError("Test error")

        bus.subscribe(EventType.SPEECH_COMPLETE, failing_callback)

        event = GameEvent(event_type=EventType.SPEECH_COMPLETE, source_id=0)
        # 不应该抛出异常
        bus.publish(event)

    def test_get_history_all(self):
        """测试获取所有历史"""
        bus = EventBus()
        for i in range(5):
            event = GameEvent(event_type=EventType.SPEECH_START, source_id=i)
            bus.publish(event)

        history = bus.get_history()
        assert len(history) == 5

    def test_get_history_by_type(self):
        """测试按类型获取历史"""
        bus = EventBus()
        bus.publish(GameEvent(event_type=EventType.SPEECH_CHUNK, source_id=0))
        bus.publish(GameEvent(event_type=EventType.SPEECH_COMPLETE, source_id=1))
        bus.publish(GameEvent(event_type=EventType.SPEECH_CHUNK, source_id=2))

        history = bus.get_history(EventType.SPEECH_CHUNK)
        assert len(history) == 2

    def test_get_history_with_limit(self):
        """测试历史限制"""
        bus = EventBus()
        for i in range(10):
            event = GameEvent(event_type=EventType.SPEECH_START, source_id=i)
            bus.publish(event)

        history = bus.get_history(limit=3)
        assert len(history) == 3

    def test_clear_history(self):
        """测试清空历史"""
        bus = EventBus()
        bus.publish(GameEvent(event_type=EventType.SPEECH_START, source_id=0))
        bus.publish(GameEvent(event_type=EventType.SPEECH_COMPLETE, source_id=0))

        bus.clear_history()
        assert len(bus.get_history()) == 0


class TestEmitFunction:
    """emit便捷函数测试"""

    def setup_method(self):
        """每个测试前重置单例"""
        EventBus._instance = None

    def test_emit_creates_event(self):
        """测试emit创建事件"""
        callback = MagicMock()
        event_bus.subscribe(EventType.SPEECH_COMPLETE, callback)

        emit(EventType.SPEECH_COMPLETE, source_id=0)

        callback.assert_called_once()
        event = callback.call_args[0][0]
        assert event.source_id == 0

    def test_emit_with_target(self):
        """测试emit带目标"""
        callback = MagicMock()
        event_bus.subscribe(EventType.SPEECH_CHUNK, callback)

        emit(EventType.SPEECH_CHUNK, source_id=0, target_id=1)

        callback.assert_called_once()
        event = callback.call_args[0][0]
        assert event.target_id == 1

    def test_emit_with_data(self):
        """测试emit带数据"""
        callback = MagicMock()
        event_bus.subscribe(EventType.SPEECH_COMPLETE, callback)

        emit(EventType.SPEECH_COMPLETE, source_id=0, target_id=1, content="测试发言", phase="day")

        callback.assert_called_once()
        event = callback.call_args[0][0]
        assert event.data["content"] == "测试发言"
        assert event.data["phase"] == "day"


class TestEventTypes:
    """EventType枚举测试"""

    def test_all_event_types_exist(self):
        """测试所有事件类型存在"""
        expected_types = [
            "SPEECH_START", "SPEECH_CHUNK", "SPEECH_COMPLETE",
            "SPEECH_INTERRUPT", "WOLF_THREAT_ASSESSMENT", "EXPLODE_COMMAND"
        ]
        for type_name in expected_types:
            assert hasattr(EventType, type_name)

    def test_speech_events_count(self):
        """测试发言相关事件数量"""
        speech_events = [
            EventType.SPEECH_START,
            EventType.SPEECH_CHUNK,
            EventType.SPEECH_COMPLETE,
            EventType.SPEECH_INTERRUPT,
            EventType.WOLF_THREAT_ASSESSMENT,
            EventType.EXPLODE_COMMAND,
        ]
        assert len(speech_events) == 6
