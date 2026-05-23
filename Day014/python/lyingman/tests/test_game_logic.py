"""游戏逻辑测试"""
import unittest
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from lying_man.game_state import GameState, Player, PlayerStatus
from lying_man.roles import RoleType, Camp, WOLF_ROLE_TYPES, GOOD_ROLE_TYPES
from lying_man.game_logic import GameLogic
from lying_man.good_roles import create_good_role
from lying_man.wolf_roles import create_wolf_role
from lying_man.neutral_roles import create_neutral_role


class TestWinCondition(unittest.TestCase):
    """胜负条件测试"""

    def setUp(self):
        """设置测试环境"""
        self.game_state = GameState()
        for i in range(8):
            self.game_state.players[i] = Player(id=i, name=f"玩家{i+1}")
        self.logic = GameLogic(self.game_state)

    def test_good_win_no_wolves(self):
        """好人获胜：狼人全部死亡"""
        self.game_state.players[0].role = create_wolf_role(RoleType.WEREWOLF)
        self.game_state.players[0].status = PlayerStatus.DEAD_NIGHT
        self.game_state.players[1].role = create_wolf_role(RoleType.WEREWOLF)
        self.game_state.players[1].status = PlayerStatus.DEAD_NIGHT
        self.game_state.players[2].role = create_good_role(RoleType.PROPHET)
        self.game_state.players[3].role = create_good_role(RoleType.VILLAGER)

        result = self.logic.check_win_condition()
        self.assertEqual(result, "good")

    def test_wolf_win_no_goods(self):
        """狼人获胜：好人全部死亡"""
        self.game_state.players[0].role = create_wolf_role(RoleType.WEREWOLF)
        self.game_state.players[1].role = create_wolf_role(RoleType.WEREWOLF)
        self.game_state.players[2].role = create_good_role(RoleType.PROPHET)
        self.game_state.players[2].status = PlayerStatus.DEAD_DAY
        self.game_state.players[3].role = create_good_role(RoleType.VILLAGER)
        self.game_state.players[3].status = PlayerStatus.DEAD_NIGHT

        result = self.logic.check_win_condition()
        self.assertEqual(result, "wolf")

    def test_love_chain_win(self):
        """人狼链第三方获胜"""
        self.game_state.lovers[0] = 1
        self.game_state.lovers[1] = 0
        self.game_state.love_chain_type = "人狼链"
        self.game_state.players[0].role = create_wolf_role(RoleType.WEREWOLF)
        self.game_state.players[1].role = create_good_role(RoleType.VILLAGER)
        for i in range(2, 8):
            self.game_state.players[i].status = PlayerStatus.DEAD_NIGHT

        result = self.logic.check_win_condition()
        self.assertEqual(result, "neutral")

    def test_game_continue(self):
        """游戏继续：双方都有存活"""
        self.game_state.players[0].role = create_wolf_role(RoleType.WEREWOLF)
        self.game_state.players[1].role = create_wolf_role(RoleType.WEREWOLF)
        self.game_state.players[2].role = create_good_role(RoleType.PROPHET)
        self.game_state.players[3].role = create_good_role(RoleType.VILLAGER)

        result = self.logic.check_win_condition()
        self.assertIsNone(result)


class TestCampJudgment(unittest.TestCase):
    """阵营判断测试"""

    def setUp(self):
        self.game_state = GameState()
        for i in range(4):
            self.game_state.players[i] = Player(id=i, name=f"玩家{i+1}")
        self.logic = GameLogic(self.game_state)

    def test_wolf_role_detection(self):
        """狼人角色检测"""
        self.assertTrue(self.logic.is_wolf_role(RoleType.WEREWOLF))
        self.assertTrue(self.logic.is_wolf_role(RoleType.WOLF_KING))
        self.assertTrue(self.logic.is_wolf_role(RoleType.WHITE_WOLF_KING))

    def test_good_role_detection(self):
        """好人角色检测"""
        self.assertTrue(self.logic.is_good_role(RoleType.PROPHET))
        self.assertTrue(self.logic.is_good_role(RoleType.WITCH))
        self.assertTrue(self.logic.is_good_role(RoleType.VILLAGER))

    def test_none_role(self):
        """空角色检测"""
        self.assertFalse(self.logic.is_wolf_role(None))
        self.assertFalse(self.logic.is_good_role(None))


class TestAlivePlayers(unittest.TestCase):
    """存活玩家测试"""

    def setUp(self):
        self.game_state = GameState()
        for i in range(4):
            self.game_state.players[i] = Player(id=i, name=f"玩家{i+1}")
        self.logic = GameLogic(self.game_state)

    def test_get_alive_players(self):
        """获取存活玩家"""
        self.game_state.players[0].status = PlayerStatus.ALIVE
        self.game_state.players[1].status = PlayerStatus.ALIVE
        self.game_state.players[2].status = PlayerStatus.DEAD_NIGHT
        self.game_state.players[3].status = PlayerStatus.DEAD_DAY

        alive = self.logic.get_alive_players()
        self.assertEqual(len(alive), 2)

    def test_get_alive_wolves(self):
        """获取存活狼人"""
        self.game_state.players[0].role = create_wolf_role(RoleType.WEREWOLF)
        self.game_state.players[0].status = PlayerStatus.ALIVE
        self.game_state.players[1].role = create_wolf_role(RoleType.WOLF_KING)
        self.game_state.players[1].status = PlayerStatus.DEAD_NIGHT
        self.game_state.players[2].role = create_good_role(RoleType.VILLAGER)

        wolves = self.logic.get_alive_wolves()
        self.assertEqual(len(wolves), 1)


class TestLoveChain(unittest.TestCase):
    """情侣链测试"""

    def setUp(self):
        self.game_state = GameState()
        for i in range(4):
            self.game_state.players[i] = Player(id=i, name=f"玩家{i+1}")
        self.logic = GameLogic(self.game_state)

    def test_love_type_human_human(self):
        """人人链"""
        self.game_state.lovers[0] = 1
        self.game_state.lovers[1] = 0
        self.game_state.players[0].role = create_good_role(RoleType.VILLAGER)
        self.game_state.players[1].role = create_good_role(RoleType.PROPHET)

        love_type = self.logic.get_love_type(0)
        self.assertEqual(love_type, "人人链")

    def test_love_type_wolf_human(self):
        """人狼链"""
        self.game_state.lovers[0] = 1
        self.game_state.lovers[1] = 0
        self.game_state.players[0].role = create_wolf_role(RoleType.WEREWOLF)
        self.game_state.players[1].role = create_good_role(RoleType.VILLAGER)

        love_type = self.logic.get_love_type(0)
        self.assertEqual(love_type, "人狼链")

    def test_no_lover(self):
        """无情侣"""
        love_type = self.logic.get_love_type(0)
        self.assertIsNone(love_type)


class TestWildChild(unittest.TestCase):
    """野孩子测试"""

    def setUp(self):
        self.game_state = GameState()
        for i in range(4):
            self.game_state.players[i] = Player(id=i, name=f"玩家{i+1}")
        self.logic = GameLogic(self.game_state)

    def test_wild_child_not_converted(self):
        """野孩子未转换"""
        self.game_state.wild_child_id = 0
        self.game_state.wild_child_idol = 1
        self.game_state.players[0].role = create_neutral_role(RoleType.WILD_CHILD)
        self.game_state.players[1].role = create_good_role(RoleType.VILLAGER)
        self.game_state.players[1].status = PlayerStatus.ALIVE

        self.assertFalse(self.logic.is_wild_child_converted())

    def test_wild_child_converted(self):
        """野孩子已转换"""
        self.game_state.wild_child_id = 0
        self.game_state.wild_child_idol = 1
        self.game_state.players[0].role = create_neutral_role(RoleType.WILD_CHILD)
        self.game_state.players[1].role = create_good_role(RoleType.VILLAGER)
        self.game_state.players[1].status = PlayerStatus.DEAD_NIGHT

        self.assertTrue(self.logic.is_wild_child_converted())


if __name__ == "__main__":
    unittest.main(verbosity=2)
