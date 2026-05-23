"""异步发言管理器和狼人监听器测试"""
import pytest
import asyncio
from unittest.mock import Mock, MagicMock, patch


class TestAsyncSpeechManager:
    """AsyncSpeechManager测试"""

    def test_create_async_speech_manager(self):
        """测试创建异步发言管理器"""
        from lying_man.async_speech import AsyncSpeechManager

        manager = AsyncSpeechManager()
        assert manager is not None

    def test_interrupt_speech(self):
        """测试中断发言"""
        from lying_man.async_speech import AsyncSpeechManager

        manager = AsyncSpeechManager()
        asyncio.run(manager.interrupt_speech(reason="狼人自爆"))

    def test_push_explode_command(self):
        """测试推送自爆指令"""
        from lying_man.async_speech import AsyncSpeechManager, ExplodeCommand, ThreatLevel

        manager = AsyncSpeechManager()
        cmd = ExplodeCommand(
            wolf_id=1,
            target_speaker_id=3,
            threat_level=ThreatLevel.HIGH,
            reason="测试"
        )
        manager.push_explode_command(cmd)

    def test_subscribe_wolf_listener(self):
        """测试狼人监听器订阅"""
        from lying_man.async_speech import AsyncSpeechManager

        manager = AsyncSpeechManager()

        def callback(speech_chunk: str, speaker_id: str):
            pass

        manager.subscribe_wolf_listener(wolf_id=1, threat_callback=callback)
        assert 1 in manager._wolf_listeners

        manager.unsubscribe_wolf_listener(wolf_id=1)
        assert 1 not in manager._wolf_listeners


class TestThreatLevel:
    """威胁等级测试"""

    def test_threat_level_values(self):
        """测试威胁等级枚举值"""
        from lying_man.async_speech import ThreatLevel

        assert ThreatLevel.SAFE.value == "safe"
        assert ThreatLevel.LOW.value == "low"
        assert ThreatLevel.MEDIUM.value == "medium"
        assert ThreatLevel.HIGH.value == "high"
        assert ThreatLevel.CRITICAL.value == "critical"

    def test_threat_level_order(self):
        """测试威胁等级顺序"""
        from lying_man.async_speech import ThreatLevel

        levels = list(ThreatLevel)
        assert ThreatLevel.SAFE in levels
        assert ThreatLevel.HIGH in levels
        assert ThreatLevel.CRITICAL in levels


class TestExplodeCommand:
    """自爆指令测试"""

    def test_create_explode_command(self):
        """测试创建自爆指令"""
        from lying_man.async_speech import ExplodeCommand, ThreatLevel

        cmd = ExplodeCommand(
            wolf_id=1,
            target_speaker_id=2,
            threat_level=ThreatLevel.HIGH,
            reason="高威胁"
        )

        assert cmd.wolf_id == 1
        assert cmd.target_speaker_id == 2
        assert cmd.threat_level == ThreatLevel.HIGH
        assert cmd.reason == "高威胁"


class TestWolfListener:
    """狼人监听器测试"""

    def test_create_wolf_listener(self):
        """测试创建狼人监听器"""
        from lying_man.wolf_listener import WolfListener
        from lying_man.async_speech import AsyncSpeechManager

        manager = AsyncSpeechManager()
        listener = WolfListener(wolf_id=1, async_speech_manager=manager)

        assert listener.wolf_id == 1
        assert listener._threat_score == 0.0
        assert listener._is_listening is False

    def test_assess_threat_with_keywords(self):
        """测试关键词威胁评估"""
        from lying_man.wolf_listener import WolfListener
        from lying_man.async_speech import AsyncSpeechManager

        manager = AsyncSpeechManager()
        listener = WolfListener(wolf_id=1, async_speech_manager=manager)

        assessment = listener.assess_threat("我是预言家要查杀3号")
        assert assessment is not None
        assert assessment.threat_level is not None

    def test_assess_threat_safe(self):
        """测试安全发言"""
        from lying_man.wolf_listener import WolfListener
        from lying_man.async_speech import AsyncSpeechManager

        manager = AsyncSpeechManager()
        listener = WolfListener(wolf_id=1, async_speech_manager=manager)

        assessment = listener.assess_threat("今天天气不错")
        assert assessment is not None

    def test_decide_explode_low_threat(self):
        """测试低威胁时不自爆"""
        from lying_man.wolf_listener import WolfListener
        from lying_man.async_speech import AsyncSpeechManager

        manager = AsyncSpeechManager()
        listener = WolfListener(wolf_id=1, async_speech_manager=manager)

        result = listener.decide_explode(threat_level="低")
        assert result is False

    def test_reset_threat_score(self):
        """测试重置威胁分数"""
        from lying_man.wolf_listener import WolfListener
        from lying_man.async_speech import AsyncSpeechManager

        manager = AsyncSpeechManager()
        listener = WolfListener(wolf_id=1, async_speech_manager=manager)

        # 重置前应该是0
        listener.reset_threat_score()
        assert listener.get_threat_score() == 0.0


class TestWolfListenerPool:
    """狼人监听器池测试"""

    def test_create_pool(self):
        """测试创建监听器池"""
        from lying_man.wolf_listener import WolfListenerPool
        from lying_man.async_speech import AsyncSpeechManager

        manager = AsyncSpeechManager()
        pool = WolfListenerPool(async_speech_manager=manager)

        assert pool is not None
        assert len(pool._listeners) == 0

    def test_create_and_get_listener(self):
        """测试创建和获取监听器"""
        from lying_man.wolf_listener import WolfListenerPool
        from lying_man.async_speech import AsyncSpeechManager

        manager = AsyncSpeechManager()
        pool = WolfListenerPool(async_speech_manager=manager)

        listener1 = pool.create_listener(wolf_id=1)
        listener2 = pool.get_listener(wolf_id=1)

        assert listener1 is listener2
        assert listener1.wolf_id == 1


class TestWolfPrompts:
    """狼人Prompt测试"""

    def test_threat_assessment_prompt_structure(self):
        """测试威胁评估Prompt结构"""
        from lying_man.wolf_prompts import WolfThreatAssessmentPrompt

        # 验证模板存在
        assert hasattr(WolfThreatAssessmentPrompt, 'TEMPLATE')
        template = WolfThreatAssessmentPrompt.TEMPLATE
        assert "狼人威胁评估" in template
        assert "{speaker_id}" in template
        assert "{current_day}" in template

    def test_threat_assessment_with_string_list(self):
        """测试威胁评估Prompt接受字符串列表参数"""
        from lying_man.wolf_prompts import get_threat_assessment_prompt

        # 测试wolf_listener传入的字符串列表格式
        alive_players = ["1.玩家A", "2.玩家B", "3.玩家C"]
        alive_wolves = ["4.狼人甲", "5.狼人乙"]
        dead_players = ["6.玩家D"]

        prompt = get_threat_assessment_prompt(
            speaker_id=1,
            speaker_name="玩家A",
            claimed_role="预言家",
            speech_content="我要查杀3号",
            current_day=1,
            alive_players=alive_players,
            alive_wolves=alive_wolves,
            sheriff_info="无",
            dead_players=dead_players,
            previous_speakers=[],
            speaker_stance=None
        )

        assert "狼人威胁评估" in prompt
        assert "1.玩家A" in prompt
        assert "4.狼人甲" in prompt
        assert "6.玩家D" in prompt

    def test_explode_decision_prompt(self):
        """测试自爆决策Prompt生成"""
        from lying_man.wolf_prompts import get_explode_decision_prompt

        prompt = get_explode_decision_prompt(
            threat_level="高",
            threat_reasons=["查杀了我的队友"],
            suggestion=True,
            explode_benefits="保护队友",
            explode_risks="损失狼人",
            my_role="普通狼人",
            my_skill="无",
            my_trait="谨慎",
            current_day=1,
            alive_count=8,
            wolf_count=3,
            good_count=5,
            wolf_advantage="劣势",
            alive_wolves=["4.狼人甲", "5.狼人乙"],
            wolf_team_status="需要保护",
            possible_targets=None
        )

        assert "自爆决策" in prompt
        assert "高" in prompt
        assert "4.狼人甲" in prompt

    def test_explode_decision_with_wolf_listener_integration(self):
        """测试WolfListener.get_explode_decision_with_llm集成调用"""
        from lying_man.wolf_listener import WolfListener
        from lying_man.async_speech import AsyncSpeechManager

        manager = AsyncSpeechManager()
        listener = WolfListener(wolf_id=1, async_speech_manager=manager)

        # 测试WolfListener的集成调用（传入字符串列表）
        prompt = listener.get_explode_decision_with_llm(
            threat_level="高",
            threat_reasons=["查杀了我的队友"],
            wolf_role="白狼王",
            suggestion=True,
            explode_benefits="带走关键神职",
            explode_risks="损失白狼王",
            alive_wolves=["4.狼人甲", "5.狼人乙"],
            possible_targets=[
                {"id": 2, "name": "预言家", "reason": "关键神职"}
            ]
        )

        assert "自爆决策" in prompt
        assert "高" in prompt
        assert "白狼王" in prompt
        assert "4.狼人甲" in prompt

    def test_last_words_prompt_structure(self):
        """测试遗言Prompt结构"""
        from lying_man.wolf_prompts import WolfLastWordsPrompt

        # 验证模板存在
        assert hasattr(WolfLastWordsPrompt, 'TEMPLATE')
        template = WolfLastWordsPrompt.TEMPLATE
        assert "遗言指挥" in template
        assert "{current_day}" in template


class TestEventSystemIntegration:
    """事件系统集成测试"""

    def test_speech_events_registered(self):
        """测试发言相关事件已注册"""
        from lying_man.event_system import EventType

        # 检查新事件类型是否存在
        assert hasattr(EventType, 'SPEECH_CHUNK')
        assert hasattr(EventType, 'SPEECH_COMPLETE')
        assert hasattr(EventType, 'SPEECH_INTERRUPT')
        assert hasattr(EventType, 'WOLF_THREAT_ASSESSMENT')
        assert hasattr(EventType, 'EXPLODE_COMMAND')

    def test_event_bus_publish_with_game_event(self):
        """测试事件发布（使用GameEvent对象）"""
        from lying_man.event_system import EventBus, EventType, GameEvent

        bus = EventBus()
        received = []

        def callback(event):
            received.append(event)

        bus.subscribe(EventType.SPEECH_CHUNK, callback)

        # 创建GameEvent对象并发布
        event = GameEvent(
            event_type=EventType.SPEECH_CHUNK,
            source_id=1,
            data={"chunk": "test"}
        )
        bus.publish(event)

        assert len(received) == 1
        assert received[0].data["chunk"] == "test"
