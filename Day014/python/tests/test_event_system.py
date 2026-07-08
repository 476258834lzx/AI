"""Unit tests for lyingman.event_system module."""
import pytest
from _test_helpers import event_system_mod

EventType = event_system_mod.EventType
GameEvent = event_system_mod.GameEvent
EventBus = event_system_mod.EventBus
EventLogger = event_system_mod.EventLogger
emit = event_system_mod.emit


@pytest.fixture(autouse=True)
def reset_event_bus():
    """Reset the EventBus singleton before each test."""
    bus = EventBus()
    bus._subscribers.clear()
    bus._global_subscribers.clear()
    bus._event_history.clear()
    yield


class TestEventType:
    def test_event_type_values(self):
        assert EventType.PLAYER_DEATH.value == "player_death"
        assert EventType.GAME_START.value == "game_start"
        assert EventType.NIGHT_START.value == "night_start"

    def test_all_event_types_have_string_values(self):
        for et in EventType:
            assert isinstance(et.value, str) and len(et.value) > 0


class TestGameEvent:
    def test_defaults(self):
        e = GameEvent(event_type=EventType.GAME_START, source_id=0)
        assert e.target_id == -1
        assert e.data == {}
        assert e.timestamp > 0

    def test_custom_data(self):
        e = GameEvent(
            event_type=EventType.SKILL_USED,
            source_id=1,
            target_id=2,
            data={"skill": "heal"},
        )
        assert e.source_id == 1
        assert e.target_id == 2
        assert e.data["skill"] == "heal"

    def test_timestamp_auto_set(self):
        e = GameEvent(event_type=EventType.GAME_START, source_id=0)
        assert e.timestamp != 0.0


class TestEventBus:
    def test_singleton(self):
        bus1 = EventBus()
        bus2 = EventBus()
        assert bus1 is bus2

    def test_subscribe_and_publish(self):
        bus = EventBus()
        received = []
        bus.subscribe(EventType.PLAYER_DEATH, lambda e: received.append(e))

        event = GameEvent(event_type=EventType.PLAYER_DEATH, source_id=1, target_id=2)
        bus.publish(event)

        assert len(received) == 1
        assert received[0].source_id == 1

    def test_subscribe_global(self):
        bus = EventBus()
        received = []
        bus.subscribe_global(lambda e: received.append(e))

        bus.publish(GameEvent(event_type=EventType.GAME_START, source_id=0))
        bus.publish(GameEvent(event_type=EventType.PLAYER_DEATH, source_id=1))

        assert len(received) == 2

    def test_unsubscribe(self):
        bus = EventBus()
        received = []
        callback = lambda e: received.append(e)
        bus.subscribe(EventType.PLAYER_DEATH, callback)
        bus.unsubscribe(EventType.PLAYER_DEATH, callback)

        bus.publish(GameEvent(event_type=EventType.PLAYER_DEATH, source_id=1))
        assert len(received) == 0

    def test_unsubscribe_nonexistent(self):
        bus = EventBus()
        bus.unsubscribe(EventType.PLAYER_DEATH, lambda e: None)

    def test_duplicate_subscribe_ignored(self):
        bus = EventBus()
        received = []
        callback = lambda e: received.append(e)
        bus.subscribe(EventType.PLAYER_DEATH, callback)
        bus.subscribe(EventType.PLAYER_DEATH, callback)

        bus.publish(GameEvent(event_type=EventType.PLAYER_DEATH, source_id=1))
        assert len(received) == 1

    def test_event_history(self):
        bus = EventBus()
        bus.publish(GameEvent(event_type=EventType.GAME_START, source_id=0))
        bus.publish(GameEvent(event_type=EventType.NIGHT_START, source_id=0))
        bus.publish(GameEvent(event_type=EventType.GAME_START, source_id=0))

        history = bus.get_history()
        assert len(history) == 3

        filtered = bus.get_history(event_type=EventType.GAME_START)
        assert len(filtered) == 2

    def test_get_history_limit(self):
        bus = EventBus()
        for i in range(10):
            bus.publish(GameEvent(event_type=EventType.GAME_START, source_id=i))

        history = bus.get_history(limit=3)
        assert len(history) == 3
        assert history[0].source_id == 7

    def test_clear_history(self):
        bus = EventBus()
        bus.publish(GameEvent(event_type=EventType.GAME_START, source_id=0))
        bus.clear_history()
        assert len(bus.get_history()) == 0

    def test_error_in_callback_does_not_propagate(self):
        bus = EventBus()

        def bad_callback(event):
            raise ValueError("test error")

        bus.subscribe(EventType.GAME_START, bad_callback)
        bus.publish(GameEvent(event_type=EventType.GAME_START, source_id=0))

    def test_error_in_global_callback_does_not_propagate(self):
        bus = EventBus()

        def bad_callback(event):
            raise RuntimeError("test error")

        bus.subscribe_global(bad_callback)
        bus.publish(GameEvent(event_type=EventType.GAME_START, source_id=0))


class TestEventLogger:
    def test_logs_events(self):
        bus = EventBus()
        logger = EventLogger(bus)

        bus.publish(GameEvent(event_type=EventType.PLAYER_DEATH, source_id=1, target_id=2))
        bus.publish(GameEvent(event_type=EventType.GAME_START, source_id=0))

        log = logger.get_log()
        assert len(log) == 2
        assert "player_death" in log[0]
        assert "目标: 2" in log[0]

    def test_log_trimmed_at_1000(self):
        bus = EventBus()
        logger = EventLogger(bus)

        for i in range(1050):
            bus.publish(GameEvent(event_type=EventType.GAME_START, source_id=i))

        log = logger.get_log()
        assert len(log) == 1000

    def test_get_log_returns_copy(self):
        bus = EventBus()
        logger = EventLogger(bus)
        bus.publish(GameEvent(event_type=EventType.GAME_START, source_id=0))

        log1 = logger.get_log()
        log1.append("extra")
        log2 = logger.get_log()
        assert len(log2) == 1


class TestEmitHelper:
    def test_emit(self):
        bus = EventBus()
        received = []
        bus.subscribe(EventType.SKILL_USED, lambda e: received.append(e))

        emit(EventType.SKILL_USED, source_id=1, target_id=2, skill="heal")

        assert len(received) == 1
        assert received[0].data["skill"] == "heal"
        assert received[0].target_id == 2
