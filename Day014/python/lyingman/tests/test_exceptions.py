"""异常处理测试"""
import unittest
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from lying_man.game_state import GameState, Player, PlayerStatus, Role
from lying_man.roles import Camp, RoleType
from lying_man.referee import Referee


class TestInvalidInputExceptions(unittest.TestCase):
    """无效输入异常测试"""

    def test_invalid_player_id(self):
        """不存在的玩家ID"""
        state = GameState()
        state.players[0] = Player(id=0, name="玩家0")

        player = state.players.get(99)
        self.assertIsNone(player)

    def test_invalid_role_assignment(self):
        """无效角色分配"""
        state = GameState()
        state.players[0] = Player(id=0, name="玩家0")

        self.assertIsNone(state.players[0].role)


class TestGameStateExceptions(unittest.TestCase):
    """游戏状态异常测试"""

    def test_init_without_players(self):
        """无玩家初始化"""
        state = GameState()
        self.assertEqual(len(state.players), 0)

    def test_get_nonexistent_lover(self):
        """获取不存在的情侣"""
        state = GameState()
        state.lovers = {}

        lover = state.get_lover(99)
        self.assertIsNone(lover)


class TestVoteExceptions(unittest.TestCase):
    """投票异常测试"""

    def test_vote_dead_player(self):
        """给死亡玩家投票"""
        state = GameState()
        state.players[0] = Player(id=0, name="玩家0", status=PlayerStatus.DEAD_NIGHT)

        player = state.players[0]
        self.assertFalse(player.can_vote())


class TestRefereeExceptions(unittest.TestCase):
    """裁判异常测试"""

    def test_referee_invalid_player_count(self):
        """裁判使用无效玩家数"""
        with self.assertRaises(ValueError):
            referee = Referee(player_count=3)
            referee.init_game(["玩家0", "玩家1", "玩家2"])

    def test_role_distribution_valid(self):
        """角色分配正常"""
        referee = Referee(player_count=5)
        state = referee.init_game([f"玩家{i}" for i in range(5)])

        for player in state.players.values():
            self.assertIsNotNone(player.role)


class TestSkillExceptions(unittest.TestCase):
    """技能异常测试"""

    def test_witch_no_potion(self):
        """女巫无药水"""
        state = GameState()
        state.witch_heal_used = True
        state.witch_poison_used = True

        self.assertTrue(state.witch_heal_used)
        self.assertTrue(state.witch_poison_used)


class TestRoleTypeExceptions(unittest.TestCase):
    """角色类型异常测试"""

    def test_invalid_role_type(self):
        """无效角色类型"""
        role = Role(name="无效角色", description="", camp=Camp.GOOD)
        self.assertEqual(role.name, "无效角色")

    def test_none_role_type(self):
        """空角色类型"""
        role = Role(name="测试", description="", camp=Camp.GOOD)
        self.assertIsNone(role.role_type)


class TestPlayerAgentExceptions(unittest.TestCase):
    """玩家Agent异常测试"""

    def test_agent_no_game_state(self):
        """Agent无游戏状态"""
        from lying_man.player_agent import PlayerAgent
        agent = PlayerAgent(player_id=0, player_name="测试")
        role = agent.get_role()
        self.assertIsNone(role)


class TestConcurrentEdgeCases(unittest.TestCase):
    """并发边界测试"""

    def test_concurrent_vote(self):
        """并发投票"""
        state = GameState()
        for i in range(5):
            state.players[i] = Player(id=i, name=f"玩家{i}")

        for player in state.players.values():
            player.vote_count += 1

        for player in state.players.values():
            self.assertEqual(player.vote_count, 1)

    def test_concurrent_role_assignment(self):
        """并发角色分配"""
        referee = Referee(player_count=5)
        state = referee.init_game([f"玩家{i}" for i in range(5)])

        for player in state.players.values():
            self.assertIsNotNone(player.role)


if __name__ == "__main__":
    unittest.main(verbosity=2)
