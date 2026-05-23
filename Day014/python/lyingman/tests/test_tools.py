"""tools模块测试 - 直接测试工具函数逻辑"""
import pytest
from lying_man.tools import (
    get_available_tools, get_night_action_tools,
)
from lying_man.game_state import GameState, Player, Role, PlayerStatus, NightPhase
from lying_man.roles import RoleType, Camp, WOLF_ROLE_TYPES


@pytest.fixture
def game_state():
    """创建测试用游戏状态"""
    players = {
        0: Player(id=0, name="玩家0", role=Role(name="狼人", description="", camp=Camp.WOLF, role_type=RoleType.WEREWOLF)),
        1: Player(id=1, name="玩家1", role=Role(name="预言家", description="", camp=Camp.GOOD, role_type=RoleType.PROPHET)),
        2: Player(id=2, name="玩家2", role=Role(name="女巫", description="", camp=Camp.GOOD, role_type=RoleType.WITCH)),
        3: Player(id=3, name="玩家3", role=Role(name="平民", description="", camp=Camp.GOOD, role_type=RoleType.VILLAGER)),
        4: Player(id=4, name="玩家4", role=Role(name="守卫", description="", camp=Camp.GOOD, role_type=RoleType.GUARDIAN)),
        5: Player(id=5, name="玩家5", role=Role(name="猎人", description="", camp=Camp.GOOD, role_type=RoleType.HUNTER)),
    }
    return GameState(players=players, current_day=1)


# ===== 工具函数测试 =====

class TestToolFunctions:
    """工具函数测试"""

    def test_get_available_tools_werewolf(self):
        """测试狼人可用工具"""
        tools = get_available_tools(RoleType.WEREWOLF)
        assert len(tools) > 0

    def test_get_available_tools_prophet(self):
        """测试预言家可用工具"""
        tools = get_available_tools(RoleType.PROPHET)
        assert len(tools) > 0

    def test_get_available_tools_witch(self):
        """测试女巫可用工具"""
        tools = get_available_tools(RoleType.WITCH)
        assert len(tools) > 0

    def test_get_available_tools_guardian(self):
        """测试守卫可用工具"""
        tools = get_available_tools(RoleType.GUARDIAN)
        assert len(tools) > 0

    def test_get_available_tools_hunter(self):
        """测试猎人可用工具"""
        tools = get_available_tools(RoleType.HUNTER)
        assert len(tools) > 0

    def test_get_available_tools_villager(self):
        """测试平民可用工具"""
        tools = get_available_tools(RoleType.VILLAGER)
        assert len(tools) > 0

    def test_get_available_tools_cupid(self):
        """测试丘比特可用工具"""
        tools = get_available_tools(RoleType.CUPID)
        assert len(tools) > 0

    def test_get_available_tools_unknown(self):
        """测试未知角色"""
        tools = get_available_tools(RoleType.BEAR)
        assert len(tools) > 0  # 默认返回投票工具

    def test_get_night_action_tools_prophet(self):
        """测试预言家夜间动作"""
        tools = get_night_action_tools(RoleType.PROPHET)
        assert "action" in tools
        assert "skip" in tools

    def test_get_night_action_tools_witch(self):
        """测试女巫夜间动作"""
        tools = get_night_action_tools(RoleType.WITCH)
        assert "heal" in tools
        assert "poison" in tools
        assert "skip_heal" in tools
        assert "skip_poison" in tools

    def test_get_night_action_tools_guardian(self):
        """测试守卫夜间动作"""
        tools = get_night_action_tools(RoleType.GUARDIAN)
        assert "action" in tools
        assert "skip" in tools

    def test_get_night_action_tools_hunter(self):
        """测试猎人夜间动作"""
        tools = get_night_action_tools(RoleType.HUNTER)
        assert "action" in tools
        assert "skip" in tools

    def test_get_night_action_tools_cupid(self):
        """测试丘比特夜间动作"""
        tools = get_night_action_tools(RoleType.CUPID)
        assert "action" in tools

    def test_get_night_action_tools_flutist(self):
        """测试吹笛人夜间动作"""
        tools = get_night_action_tools(RoleType.FLUTIST)
        assert "action" in tools

    def test_get_night_action_tools_fox(self):
        """测试狐狸夜间动作"""
        tools = get_night_action_tools(RoleType.FOX)
        assert "action" in tools

    def test_get_night_action_tools_unknown(self):
        """测试未知角色夜间动作"""
        tools = get_night_action_tools(RoleType.VILLAGER)
        assert tools == {}


# ===== 游戏状态测试 =====

class TestGameStateTools:
    """GameState工具方法测试"""

    def test_get_alive_players(self, game_state):
        """测试获取存活玩家"""
        alive = game_state.get_alive_players()
        assert len(alive) == 6

    def test_get_alive_players_with_dead(self, game_state):
        """测试有死亡玩家时获取存活"""
        game_state.players[0].status = PlayerStatus.DEAD_NIGHT
        alive = game_state.get_alive_players()
        assert len(alive) == 5
        assert all(p.is_alive() for p in alive)

    def test_get_players_by_camp_wolf(self, game_state):
        """测试获取狼人阵营"""
        wolves = game_state.get_players_by_camp("wolf")
        assert len(wolves) == 1
        assert wolves[0].id == 0

    def test_get_players_by_camp_good(self, game_state):
        """测试获取好人阵营"""
        goods = game_state.get_players_by_camp("good")
        assert len(goods) == 5

    def test_set_lovers(self, game_state):
        """测试设置情侣"""
        game_state.set_lovers(1, 2)
        assert game_state.get_lover(1) == 2
        assert game_state.get_lover(2) == 1

    def test_is_lover(self, game_state):
        """测试判断情侣"""
        game_state.set_lovers(1, 2)
        assert game_state.is_lover(1, 2) is True
        assert game_state.is_lover(1, 3) is False

    def test_get_love_type_wolf_human(self, game_state):
        """测试人狼链"""
        game_state.set_lovers(0, 1)  # 狼人和预言家
        love_type = game_state.get_love_type(0)
        assert love_type == "人狼链"

    def test_get_love_type_human_human(self, game_state):
        """测试人人链"""
        game_state.set_lovers(1, 3)  # 预言家和平民
        love_type = game_state.get_love_type(1)
        assert love_type == "人人链"

    def test_get_love_type_wolf_wolf(self, game_state):
        """测试狼狼链"""
        # 创建一个额外的狼人
        game_state.players[6] = Player(id=6, name="玩家6", role=Role(name="狼人", description="", camp=Camp.WOLF, role_type=RoleType.WEREWOLF))
        game_state.set_lovers(0, 6)
        love_type = game_state.get_love_type(0)
        assert love_type == "狼狼链"

    def test_is_wild_child_converted_false(self, game_state):
        """测试野孩子未转换"""
        game_state.wild_child_id = 0
        game_state.wild_child_idol = 1
        assert game_state.is_wild_child_converted() is False

    def test_is_wild_child_converted_true(self, game_state):
        """测试野孩子已转换"""
        game_state.wild_child_id = 0
        game_state.wild_child_idol = 1
        game_state.players[1].status = PlayerStatus.DEAD_NIGHT
        assert game_state.is_wild_child_converted() is True

    def test_is_cursed(self, game_state):
        """测试被迷惑状态"""
        game_state.flutist_charmed_ids = [1, 2]
        assert game_state.is_cursed(1) is True
        assert game_state.is_cursed(3) is False

    def test_get_wolves(self, game_state):
        """测试获取狼人"""
        wolves = game_state.get_wolves()
        assert len(wolves) == 1
        assert wolves[0].role.is_wolf() is True

    def test_get_goods(self, game_state):
        """测试获取好人"""
        goods = game_state.get_goods()
        assert len(goods) == 5


# ===== 玩家状态测试 =====

class TestPlayerStatus:
    """玩家状态测试"""

    def test_player_is_alive(self, game_state):
        """测试玩家存活状态"""
        assert game_state.players[0].is_alive() is True
        game_state.players[0].status = PlayerStatus.DEAD_NIGHT
        assert game_state.players[0].is_alive() is False

    def test_player_can_vote(self, game_state):
        """测试玩家投票权限"""
        assert game_state.players[1].can_vote() is True
        game_state.players[1].status = PlayerStatus.DEAD_NIGHT
        assert game_state.players[1].can_vote() is False

    def test_player_cursed_cannot_vote(self, game_state):
        """测试被迷惑玩家不能投票"""
        game_state.players[1].is_cursed = True
        assert game_state.players[1].can_vote() is False


# ===== 角色技能测试 =====

class TestRoleSkills:
    """角色技能测试"""

    def test_wolf_is_wolf(self, game_state):
        """测试狼人角色判断"""
        assert game_state.players[0].role.is_wolf() is True

    def test_prophet_is_not_wolf(self, game_state):
        """测试预言家不是狼人"""
        assert game_state.players[1].role.is_wolf() is False

    def test_wolf_is_god(self, game_state):
        """测试狼人不是神职"""
        assert game_state.players[0].role.is_god() is False

    def test_prophet_is_god(self, game_state):
        """测试预言家是神职"""
        assert game_state.players[1].role.is_god() is True

    def test_witch_is_god(self, game_state):
        """测试女巫是神职"""
        assert game_state.players[2].role.is_god() is True

    def test_guardian_is_god(self, game_state):
        """测试守卫是神职"""
        assert game_state.players[4].role.is_god() is True

    def test_hunter_is_god(self, game_state):
        """测试猎人是神职"""
        assert game_state.players[5].role.is_god() is True

    def test_villager_not_god(self, game_state):
        """测试平民不是神职"""
        assert game_state.players[3].role.is_god() is False


# ===== WOLF_ROLE_TYPES测试 =====

class TestWolfRoles:
    """狼人角色类型测试"""

    def test_werewolf_in_wolf_roles(self):
        """测试普通狼人"""
        assert RoleType.WEREWOLF in WOLF_ROLE_TYPES

    def test_wolf_king_in_wolf_roles(self):
        """测试狼王"""
        assert RoleType.WOLF_KING in WOLF_ROLE_TYPES

    def test_white_wolf_king_in_wolf_roles(self):
        """测试白狼王"""
        assert RoleType.WHITE_WOLF_KING in WOLF_ROLE_TYPES

    def test_wolf_beauty_in_wolf_roles(self):
        """测试狼美人"""
        assert RoleType.WOLF_BEAUTY in WOLF_ROLE_TYPES

    def test_evil_knight_in_wolf_roles(self):
        """测试恶灵骑士"""
        assert RoleType.EVIL_KNIGHT in WOLF_ROLE_TYPES

    def test_prophet_not_in_wolf_roles(self):
        """测试预言家不是狼人"""
        assert RoleType.PROPHET not in WOLF_ROLE_TYPES

    def test_villager_not_in_wolf_roles(self):
        """测试平民不是狼人"""
        assert RoleType.VILLAGER not in WOLF_ROLE_TYPES


# ===== NightPhase测试 =====

class TestNightPhase:
    """夜间阶段测试"""

    def test_night_phase_values(self):
        """测试夜间阶段枚举值"""
        assert NightPhase.WOLF_DISCUSS.value == "wolf_discuss"
        assert NightPhase.WOLF_KILL.value == "wolf_kill"
        assert NightPhase.SEER_CHECK.value == "seer_check"
        assert NightPhase.WITCH_HEAL.value == "witch_heal"
        assert NightPhase.WITCH_POISON.value == "witch_poison"
        assert NightPhase.GUARDIAN_PROTECT.value == "guardian_protect"
        assert NightPhase.HUNTER_CHOICE.value == "hunter_choice"
