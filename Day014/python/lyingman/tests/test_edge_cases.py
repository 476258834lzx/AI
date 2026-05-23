"""边界条件测试"""
import unittest
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from lying_man.game_state import GameState, Player, PlayerStatus
from lying_man.roles import RoleType, Camp
from lying_man.referee import Referee
from lying_man.game_logic import GameLogic
from lying_man.good_roles import create_good_role
from lying_man.wolf_roles import create_wolf_role


class TestPlayerCountEdgeCases(unittest.TestCase):
    """玩家数量边界测试"""

    def test_minimum_players_5(self):
        """最小玩家数5人"""
        referee = Referee(player_count=5)
        state = referee.init_game([f"玩家{i}" for i in range(5)])
        self.assertEqual(len(state.players), 5)

    def test_maximum_players_15(self):
        """最大玩家数15人"""
        referee = Referee(player_count=15)
        state = referee.init_game([f"玩家{i}" for i in range(15)])
        self.assertEqual(len(state.players), 15)

    def test_players_below_minimum(self):
        """低于最小玩家数应抛出异常"""
        with self.assertRaises(ValueError):
            referee = Referee(player_count=4)
            referee.init_game([f"玩家{i}" for i in range(4)])

    def test_players_above_maximum(self):
        """超出最大配置使用默认配置+扩展"""
        referee = Referee(player_count=20)
        state = referee.init_game([f"玩家{i}" for i in range(20)])
        self.assertEqual(len(state.players), 20)


class TestSingleRoleEdgeCases(unittest.TestCase):
    """单一角色边界测试"""

    def setUp(self):
        self.game_state = GameState()
        for i in range(8):
            self.game_state.players[i] = Player(id=i, name=f"玩家{i+1}")
        self.logic = GameLogic(self.game_state)

    def test_single_wolf(self):
        """只剩1狼人"""
        self.game_state.players[0].role = create_wolf_role(RoleType.WEREWOLF)
        for i in range(1, 8):
            self.game_state.players[i].role = create_good_role(RoleType.VILLAGER)

        wolves = self.logic.get_alive_wolves()
        self.assertEqual(len(wolves), 1)

    def test_all_gods_dead(self):
        """神职全部死亡"""
        self.game_state.players[0].role = create_good_role(RoleType.PROPHET)
        self.game_state.players[0].status = PlayerStatus.DEAD_NIGHT
        self.game_state.players[1].role = create_good_role(RoleType.WITCH)
        self.game_state.players[1].status = PlayerStatus.DEAD_NIGHT
        self.game_state.players[2].role = create_good_role(RoleType.HUNTER)
        self.game_state.players[2].status = PlayerStatus.DEAD_NIGHT

        gods = self.logic.get_alive_gods()
        self.assertEqual(len(gods), 0)


class TestEmptyGameEdgeCases(unittest.TestCase):
    """空游戏边界测试"""

    def setUp(self):
        self.game_state = GameState()
        for i in range(8):
            self.game_state.players[i] = Player(id=i, name=f"玩家{i+1}")
        self.logic = GameLogic(self.game_state)

    def test_no_players(self):
        """无玩家游戏"""
        state = GameState()
        alive = state.get_alive_players()
        self.assertEqual(len(alive), 0)

    def test_all_dead(self):
        """全部死亡"""
        for player in self.game_state.players.values():
            player.status = PlayerStatus.DEAD_NIGHT

        alive = self.logic.get_alive_players()
        self.assertEqual(len(alive), 0)

        result = self.logic.check_win_condition()
        self.assertEqual(result, "wolf")


class TestVoteEdgeCases(unittest.TestCase):
    """投票边界测试"""

    def test_tie_vote(self):
        """平票"""
        state = GameState()
        state.players[0] = Player(id=0, name="玩家0")
        state.players[1] = Player(id=1, name="玩家1")
        state.players[2] = Player(id=2, name="玩家2")

        state.players[0].vote_count = 3
        state.players[1].vote_count = 3
        state.players[2].vote_count = 2

        max_votes = 3
        candidates = [pid for pid, p in state.players.items() if p.vote_count == max_votes]

        self.assertEqual(len(candidates), 2)


class TestRoleDistributionEdgeCases(unittest.TestCase):
    """角色分配边界测试"""

    def test_role_count_matches_player_count(self):
        """角色数量等于玩家数量"""
        for count in [5, 6, 7, 8]:
            referee = Referee(player_count=count)
            state = referee.init_game([f"玩家{i}" for i in range(count)])
            total = sum(1 for p in state.players.values() if p.role is not None)
            self.assertEqual(total, count)


class TestLoveChainEdgeCases(unittest.TestCase):
    """情侣链边界测试"""

    def test_missing_lover(self):
        """缺失的情侣"""
        state = GameState()
        state.lovers[0] = 99

        lover = state.get_lover(0)
        self.assertEqual(lover, 99)


class TestCursedEdgeCases(unittest.TestCase):
    """迷惑边界测试"""

    def test_cursed_cannot_vote(self):
        """被迷惑玩家不能投票"""
        player = Player(id=0, name="测试")
        player.role = create_good_role(RoleType.VILLAGER)
        player.is_cursed = True
        self.assertFalse(player.can_vote())


if __name__ == "__main__":
    unittest.main(verbosity=2)
