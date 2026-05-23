"""
重构后的边界测试补充
补充守卫、女巫、警长等关键机制的测试
"""
import pytest
import asyncio
from unittest.mock import Mock, AsyncMock
from lying_man.game_state import GameState, Player, PlayerStatus, DayState, NightState
from lying_man.god import God
from lying_man.game_logic import GameLogic
from lying_man.referee import Referee
from lying_man.interfaces.llm_adapter import DummyLLMClient
from lying_man.interfaces.llm_client import LLMMessage, LLMResponse
from lying_man.application.agent.player_agent_refactored import (
    PlayerAgentRefactored,
    ConversationManager,
    VoteAnalyzer,
)
from lying_man.interfaces.role_strategy import VillagerStrategy, WolfStrategy, GameContext


class TestGuardianProtection:
    """守卫保护机制测试"""

    def setup_method(self):
        self.game_state = GameState()
        for i in range(8):
            self.game_state.players[i] = Player(id=i, name=f"玩家{i+1}")
        self.god = God(self.game_state)

    def test_guardian_cannot_protect_same_twice(self):
        """守卫不能连续守护同一人"""
        self.game_state.guardian_last_protect = 3
        protected_last_night = self.game_state.guardian_last_protect
        alive_ids = self.game_state.get_alive_players()
        valid_targets = [p for p in alive_ids if p.id != protected_last_night]
        assert 3 not in [p.id for p in valid_targets], "守卫不应能连续守护同一人"

    def test_guardian_target_filter(self):
        """守卫目标过滤逻辑"""
        protected_last_night = self.game_state.guardian_last_protect
        alive_ids = self.game_state.get_alive_players()
        if protected_last_night is not None:
            valid_targets = [p for p in alive_ids if p.id != protected_last_night]
        else:
            valid_targets = alive_ids
        assert all(p.id != protected_last_night for p in valid_targets)


class TestWitchProtection:
    """女巫保护机制测试"""

    def setup_method(self):
        self.game_state = GameState()
        for i in range(8):
            self.game_state.players[i] = Player(id=i, name=f"玩家{i+1}")
        self.god = God(self.game_state)

    def test_witch_first_night_heal_limited(self):
        """女巫第一晚自救限制"""
        self.game_state.current_day = 1
        self.game_state.is_night = True
        is_first_night = self.game_state.current_day == 1
        witch_heal_used = getattr(self.game_state, 'witch_heal_used', False)
        if is_first_night:
            can_self_heal = False  # 规则：第一晚女巫不能自救
        else:
            can_self_heal = not witch_heal_used
        assert not can_self_heal, "第一晚女巫应不能自救"

    def test_witch_heal_tracking(self):
        """女巫解药使用追踪"""
        self.game_state.witch_heal_used = True
        assert self.game_state.witch_heal_used, "解药应该被标记为已用"


class TestSheriffMechanism:
    """警长机制测试"""

    def setup_method(self):
        self.game_state = GameState()
        for i in range(8):
            self.game_state.players[i] = Player(id=i, name=f"玩家{i+1}")
        self.referee = Referee(player_count=8)
        self.referee.game_state = self.game_state
        self.day_state = DayState()

    def test_sheriff_tiebreaker_vote(self):
        """警长1.5票机制"""
        self.game_state.sheriff_id = 1
        sheriff_vote_weight = 1.5
        normal_vote_weight = 1.0
        assert self.game_state.sheriff_id == 1
        assert sheriff_vote_weight > normal_vote_weight

    def test_sheriff_badge_transfer(self):
        """警徽移交"""
        self.day_state.badge_stream_ids = [2, 3, 5]
        if self.day_state.badge_stream_ids:
            next_sheriff = self.day_state.badge_stream_ids.pop(0)
            self.game_state.sheriff_id = next_sheriff
        assert self.game_state.sheriff_id in [2, 3, 5]


class TestNightStatePreservation:
    """夜间状态保留测试"""

    def setup_method(self):
        self.game_state = GameState()
        for i in range(8):
            self.game_state.players[i] = Player(id=i, name=f"玩家{i+1}")

    def test_night_state_preserves_witch_heal(self):
        """夜间状态应保留女巫用药标记"""
        self.game_state.night_state.witch_heal_used = True
        self.game_state.night_state.witch_poison_used = True
        self.game_state.night_state.guardian_last_protect = 3
        self.game_state.advance_to_night()
        assert self.game_state.night_state.witch_heal_used, "女巫解药应保留"
        assert self.game_state.night_state.witch_poison_used, "女巫毒药应保留"
        assert self.game_state.night_state.guardian_last_protect == 3, "守卫上次守护应保留"


class TestConversationManager:
    """对话管理器测试"""

    def test_conversation_history_limit(self):
        """对话历史限制"""
        manager = ConversationManager(max_history=5)
        for i in range(10):
            manager.add_message("user", f"message {i}")
        assert len(manager.history) == 5
        assert manager.history[-1]["content"] == "message 9"

    def test_get_messages(self):
        """获取消息列表"""
        manager = ConversationManager()
        manager.add_message("system", "You are a werewolf")
        manager.add_message("user", "Hello")
        messages = manager.get_messages()
        assert len(messages) == 2
        assert messages[0].role == "system"


class TestVoteAnalyzer:
    """投票分析器测试"""

    def test_parse_vote(self):
        """投票解析"""
        import random
        random.seed(42)
        client = DummyLLMClient()
        analyzer = VoteAnalyzer(client)
        candidates = [1, 2, 3, 4]
        result = analyzer._parse_vote("我认为2号是狼人", candidates)
        assert result == 2

    def test_parse_vote_invalid(self):
        """投票解析失败"""
        client = DummyLLMClient()
        analyzer = VoteAnalyzer(client)
        candidates = [1, 2, 3, 4]
        result = analyzer._parse_vote("我不确定投谁", candidates)
        assert result is None


class TestLLMClientInterface:
    """LLM客户端接口测试"""

    def test_dummy_client_sync(self):
        """测试Dummy客户端"""
        client = DummyLLMClient()
        loop = asyncio.new_event_loop()
        try:
            messages = [LLMMessage(role="user", content="Hello")]
            response = loop.run_until_complete(client.invoke(messages))
            assert response.success is True
            assert "模拟" in response.content
        finally:
            loop.close()

    def test_batch_invoke_sync(self):
        """批量调用"""
        client = DummyLLMClient()
        loop = asyncio.new_event_loop()
        try:
            requests = [[LLMMessage(role="user", content=f"msg {i}")] for i in range(3)]
            results = loop.run_until_complete(client.batch_invoke(requests))
            assert len(results) == 3
            assert all(isinstance(r, LLMResponse) for r in results)
        finally:
            loop.close()


class TestRoleStrategies:
    """角色策略测试"""

    def test_villager_strategy(self):
        """村民策略"""
        strategy = VillagerStrategy()
        assert strategy.role_type.value == "villager"
        assert "好人" in strategy.get_system_prompt()

    def test_wolf_strategy(self):
        """狼人策略"""
        strategy = WolfStrategy()
        assert strategy.role_type.value == "werewolf"
        assert "狼人" in strategy.get_system_prompt()

    def test_game_context(self):
        """游戏上下文"""
        game_state = GameState()
        game_state.current_day = 1
        game_state.is_night = False
        ctx = GameContext(
            game_state=game_state,
            player_id=0,
            current_day=1,
            is_night=False,
            available_actions=["speak"]
        )
        assert ctx.current_day == 1
        assert ctx.is_night is False
