"""游戏状态测试"""
import unittest
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from lying_man.game_state import (
    GameState, Player, PlayerStatus, Role, Round, RoundPhase, NightAction, NightPhase
)
from lying_man.roles import Camp, RoleType


class TestPlayerStatus(unittest.TestCase):
    """玩家状态测试"""

    def test_player_alive(self):
        """存活状态"""
        player = Player(id=0, name="测试玩家")
        self.assertTrue(player.is_alive())
        self.assertEqual(player.status, PlayerStatus.ALIVE)

    def test_player_dead_night(self):
        """夜间死亡"""
        player = Player(id=0, name="测试玩家", status=PlayerStatus.DEAD_NIGHT)
        self.assertFalse(player.is_alive())

    def test_can_vote_dead(self):
        """死亡玩家不可投票"""
        player = Player(id=0, name="测试玩家", status=PlayerStatus.DEAD_NIGHT)
        self.assertFalse(player.can_vote())

    def test_can_vote_cursed(self):
        """被迷惑玩家不可投票"""
        player = Player(id=0, name="测试玩家")
        player.role = Role(name="平民", description="", camp=Camp.GOOD)
        player.is_cursed = True
        self.assertFalse(player.can_vote())


class TestPlayerToDict(unittest.TestCase):
    """玩家字典转换测试"""

    def test_to_dict_with_role(self):
        """带角色信息的字典"""
        player = Player(id=0, name="测试玩家")
        player.role = Role(name="预言家", description="每晚查验", camp=Camp.GOOD)

        data = player.to_dict(hide_role=False)
        self.assertEqual(data["id"], 0)
        self.assertEqual(data["role"], "预言家")

    def test_to_dict_hidden_role(self):
        """隐藏角色信息"""
        player = Player(id=0, name="测试玩家")
        player.role = Role(name="预言家", description="每晚查验", camp=Camp.GOOD)

        data = player.to_dict(hide_role=True)
        self.assertNotIn("role", data)


class TestGameState(unittest.TestCase):
    """游戏状态测试"""

    def setUp(self):
        self.state = GameState()

    def test_get_alive_players(self):
        """获取存活玩家"""
        for i in range(5):
            self.state.players[i] = Player(id=i, name=f"玩家{i}")

        self.state.players[0].status = PlayerStatus.DEAD_NIGHT
        self.state.players[2].status = PlayerStatus.DEAD_DAY
        self.state.players[4].status = PlayerStatus.DEAD_NIGHT

        alive = self.state.get_alive_players()
        self.assertEqual(len(alive), 2)

    def test_get_players_by_camp(self):
        """按阵营获取玩家"""
        self.state.players[0] = Player(id=0, name="狼1")
        self.state.players[1] = Player(id=1, name="狼2")
        self.state.players[2] = Player(id=2, name="好人1")
        self.state.players[3] = Player(id=3, name="好人2")

        self.state.players[0].role = Role(name="狼人", description="", camp=Camp.WOLF)
        self.state.players[1].role = Role(name="狼王", description="", camp=Camp.WOLF)
        self.state.players[2].role = Role(name="预言家", description="", camp=Camp.GOOD)
        self.state.players[3].role = Role(name="平民", description="", camp=Camp.GOOD)

        wolves = self.state.get_players_by_camp("wolf")
        goods = self.state.get_players_by_camp("good")

        self.assertEqual(len(wolves), 2)
        self.assertEqual(len(goods), 2)


class TestLovers(unittest.TestCase):
    """情侣关系测试"""

    def setUp(self):
        self.state = GameState()

    def test_set_lovers(self):
        """设置情侣"""
        self.state.set_lovers(0, 1)

        self.assertEqual(self.state.get_lover(0), 1)
        self.assertEqual(self.state.get_lover(1), 0)
        self.assertTrue(self.state.is_lover(0, 1))

    def test_not_lovers(self):
        """非情侣"""
        self.assertFalse(self.state.is_lover(0, 1))


class TestCursed(unittest.TestCase):
    """迷惑状态测试"""

    def setUp(self):
        self.state = GameState()
        self.state.flutist_charmed_ids = [0, 2, 4]

    def test_is_cursed(self):
        """被迷惑检查"""
        self.assertTrue(self.state.is_cursed(0))
        self.assertTrue(self.state.is_cursed(2))
        self.assertFalse(self.state.is_cursed(1))


class TestRole(unittest.TestCase):
    """角色测试"""

    def test_is_wolf(self):
        """狼人判断"""
        role = Role(name="狼人", description="", camp=Camp.WOLF)
        self.assertTrue(role.is_wolf())

    def test_is_god(self):
        """神职判断"""
        role = Role(name="预言家", description="", camp=Camp.GOOD)
        self.assertTrue(role.is_god())


class TestNeutralRoles(unittest.TestCase):
    """中立角色测试"""

    def setUp(self):
        self.state = GameState()

    def test_set_cupid(self):
        """设置丘比特"""
        self.state.set_cupid_id(5)
        self.assertEqual(self.state.cupid_id, 5)

    def test_set_flutist(self):
        """设置吹笛人"""
        self.state.set_flutist_id(3)
        self.assertEqual(self.state.flutist_id, 3)

    def test_set_wild_child(self):
        """设置野孩子"""
        self.state.set_wild_child_id(2)
        self.state.set_wild_child_idol(4)

        self.assertEqual(self.state.wild_child_id, 2)
        self.assertEqual(self.state.wild_child_idol, 4)


class TestWildChildConversion(unittest.TestCase):
    """野孩子转换测试"""

    def test_not_converted(self):
        """未转换"""
        state = GameState()
        state.wild_child_id = 0
        state.wild_child_idol = 1
        state.players[0] = Player(id=0, name="野孩子")
        state.players[1] = Player(id=1, name="偶像")

        self.assertFalse(state.is_wild_child_converted())

    def test_converted_idol_dead(self):
        """偶像死亡已转换"""
        state = GameState()
        state.wild_child_id = 0
        state.wild_child_idol = 1
        state.players[0] = Player(id=0, name="野孩子")
        state.players[1] = Player(id=1, name="偶像", status=PlayerStatus.DEAD_NIGHT)

        self.assertTrue(state.is_wild_child_converted())


class TestLoveChainAlone(unittest.TestCase):
    """人狼链存活测试"""

    def test_human_wolf_couple_alone(self):
        """人狼链存活到最后"""
        state = GameState()

        for i in range(8):
            state.players[i] = Player(id=i, name=f"玩家{i}")

        state.lovers[0] = 1
        state.lovers[1] = 0
        state.love_chain_type = "人狼链"

        state.players[0].role = Role(name="狼人", description="", camp=Camp.WOLF)
        state.players[1].role = Role(name="平民", description="", camp=Camp.GOOD)

        for i in range(2, 8):
            state.players[i].status = PlayerStatus.DEAD_NIGHT

        self.assertTrue(state.is_love_chain_alone())


class TestGodView(unittest.TestCase):
    """上帝视角测试"""

    def test_to_god_view(self):
        """上帝视角完整信息"""
        state = GameState()
        for i in range(4):
            state.players[i] = Player(id=i, name=f"玩家{i}")
            state.players[i].role = Role(name="预言家", description="", camp=Camp.GOOD)

        state.current_day = 3

        view = state.to_god_view()
        self.assertEqual(view["current_day"], 3)
        self.assertEqual(len(view["players"]), 4)


class TestPlayerView(unittest.TestCase):
    """玩家视角测试"""

    def test_to_player_view(self):
        """玩家视角隐藏他人角色"""
        state = GameState()
        for i in range(4):
            state.players[i] = Player(id=i, name=f"玩家{i}")
            state.players[i].role = Role(name="预言家" if i == 0 else "狼人",
                                        description="", camp=Camp.GOOD if i == 0 else Camp.WOLF)

        view = state.to_player_view(0)

        self.assertEqual(view["my_id"], 0)
        self.assertEqual(view["players"][0]["role"], "预言家")
        self.assertNotIn("role", view["players"][1])


if __name__ == "__main__":
    unittest.main(verbosity=2)
