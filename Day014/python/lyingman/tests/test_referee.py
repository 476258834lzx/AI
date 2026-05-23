"""referee模块测试"""
import pytest
from lying_man.referee import Referee, ROLE_CONFIGS, SPECIAL_WOLF_POOL, NEUTRAL_ROLE_POOL
from lying_man.game_state import GameState, Player, Role, PlayerStatus
from lying_man.roles import RoleType, Camp


class TestRefereeInitialization:
    """Referee初始化测试"""

    def test_referee_init_default(self):
        """测试默认初始化"""
        referee = Referee()
        assert referee.player_count == 8
        assert referee.game_state is None
        assert referee.game_logic is None

    def test_referee_init_custom_count(self):
        """测试自定义玩家数量"""
        referee = Referee(player_count=6)
        assert referee.player_count == 6

    def test_is_explosion_mode(self):
        """测试屠城局判断"""
        referee_5 = Referee(player_count=5)
        assert referee_5.is_explosion_mode is True

        referee_9 = Referee(player_count=9)
        assert referee_9.is_explosion_mode is False


class TestRoleDistribution:
    """角色分发测试"""

    def test_init_game_creates_players(self):
        """测试初始化游戏创建玩家"""
        referee = Referee(player_count=6)
        player_names = [f"玩家{i}" for i in range(6)]
        game_state = referee.init_game(player_names)

        assert len(game_state.players) == 6
        for i in range(6):
            assert i in game_state.players
            assert game_state.players[i].name == f"玩家{i}"

    def test_distribute_roles_counts(self):
        """测试角色分发数量正确"""
        referee = Referee(player_count=8)
        player_names = [f"玩家{i}" for i in range(8)]
        referee.init_game(player_names)
        referee.distribute_roles()

        role_counts = referee.get_role_distribution()
        total = sum(role_counts.values())
        assert total == 8

    def test_distribute_roles_has_wolves(self):
        """测试角色分发包含狼人"""
        referee = Referee(player_count=8)
        player_names = [f"玩家{i}" for i in range(8)]
        referee.init_game(player_names)
        referee.distribute_roles()

        wolves = referee.get_wolves()
        assert len(wolves) >= 1

    def test_distribute_roles_all_players_have_role(self):
        """测试所有玩家都有角色"""
        referee = Referee(player_count=8)
        player_names = [f"玩家{i}" for i in range(8)]
        referee.init_game(player_names)
        referee.distribute_roles()

        for player in referee.game_state.players.values():
            assert player.role is not None

    def test_role_configs_exist(self):
        """测试角色配置存在"""
        for count in range(5, 16):
            assert count in ROLE_CONFIGS

    def test_role_configs_structure(self):
        """测试角色配置结构"""
        config = ROLE_CONFIGS[8]
        assert "wolf" in config
        assert "good" in config
        assert "neutral" in config
        assert len(config["wolf"]) + len(config["good"]) + len(config["neutral"]) == 8


class TestRoleConfigs:
    """角色配置测试"""

    @pytest.mark.parametrize("count", [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15])
    def test_role_configs_player_count_match(self, count):
        """测试各人数配置总数匹配"""
        config = ROLE_CONFIGS[count]
        total = len(config["wolf"]) + len(config["good"]) + len(config["neutral"])
        assert total == count

    def test_special_wolf_pool_not_empty(self):
        """测试特殊狼人池非空"""
        assert len(SPECIAL_WOLF_POOL) > 0

    def test_neutral_role_pool_not_empty(self):
        """测试中立角色池非空"""
        assert len(NEUTRAL_ROLE_POOL) > 0


class TestCupidLink:
    """丘比特连线测试"""

    def test_set_cupid_link(self):
        """测试设置情侣"""
        referee = Referee(player_count=8)
        player_names = [f"玩家{i}" for i in range(8)]
        referee.init_game(player_names)

        referee.set_cupid_link(0, 1)

        assert referee.game_state.get_lover(0) == 1
        assert referee.game_state.get_lover(1) == 0


class TestWildChild:
    """野孩子测试"""

    def test_wild_child_convert(self):
        """测试野孩子选择偶像"""
        referee = Referee(player_count=8)
        player_names = [f"玩家{i}" for i in range(8)]
        referee.init_game(player_names)

        referee.wild_child_convert(idol_id=1)

        assert referee.game_state.wild_child_idol == 1


class TestEffectiveCamp:
    """实际阵营测试"""

    def test_effective_camp_wolf(self):
        """测试狼人阵营"""
        referee = Referee(player_count=8)
        player_names = [f"玩家{i}" for i in range(8)]
        referee.init_game(player_names)

        wolves = referee.get_wolves()
        assert len(wolves) > 0

        for wolf in wolves:
            assert referee.get_effective_camp(wolf.id) == Camp.WOLF

    def test_effective_camp_good(self):
        """测试好人阵营"""
        referee = Referee(player_count=8)
        player_names = [f"玩家{i}" for i in range(8)]
        referee.init_game(player_names)

        goods = referee.get_goods()
        for good in goods:
            camp = referee.get_effective_camp(good.id)
            assert camp in [Camp.GOOD, Camp.NEUTRAL]

    def test_is_wolf_role(self):
        """测试判断狼人角色"""
        referee = Referee()
        assert referee.is_wolf_role(RoleType.WEREWOLF) is True
        assert referee.is_wolf_role(RoleType.WOLF_KING) is True
        assert referee.is_wolf_role(RoleType.WHITE_WOLF_KING) is True
        assert referee.is_wolf_role(RoleType.WOLF_BEAUTY) is True
        assert referee.is_wolf_role(RoleType.EVIL_KNIGHT) is True
        assert referee.is_wolf_role(RoleType.PROPHET) is False
        assert referee.is_wolf_role(RoleType.VILLAGER) is False


class TestWinCondition:
    """胜负判定测试"""

    def test_check_win_condition_no_wolves(self):
        """测试狼人全死时好人胜利"""
        referee = Referee(player_count=5)
        player_names = [f"玩家{i}" for i in range(5)]
        referee.init_game(player_names)

        # 杀死所有狼人
        for player in referee.game_state.players.values():
            if player.role and referee.is_wolf_role(player.role.role_type):
                player.status = PlayerStatus.DEAD_NIGHT

        result = referee.check_win_condition()
        assert result == "good"

    def test_check_win_condition_no_goods(self):
        """测试好人全死时狼人胜利"""
        referee = Referee(player_count=5)
        player_names = [f"玩家{i}" for i in range(5)]
        referee.init_game(player_names)

        # 杀死所有好人
        for player in referee.game_state.players.values():
            if player.role and not referee.is_wolf_role(player.role.role_type):
                player.status = PlayerStatus.DEAD_NIGHT

        result = referee.check_win_condition()
        assert result == "wolf"

    def test_check_win_condition_game_continues(self):
        """测试游戏继续"""
        referee = Referee(player_count=8)
        player_names = [f"玩家{i}" for i in range(8)]
        referee.init_game(player_names)

        result = referee.check_win_condition()
        assert result is None


class TestHandlePlayerDeath:
    """玩家死亡处理测试"""

    def test_eliminate_player_vote(self):
        """测试投票处决"""
        referee = Referee(player_count=8)
        player_names = [f"玩家{i}" for i in range(8)]
        referee.init_game(player_names)

        referee.eliminate_player(3, cause="vote")

        assert referee.game_state.players[3].status == PlayerStatus.DEAD_DAY

    def test_eliminate_player_night(self):
        """测试夜间死亡"""
        referee = Referee(player_count=8)
        player_names = [f"玩家{i}" for i in range(8)]
        referee.init_game(player_names)

        referee.eliminate_player(3, cause="night")

        assert referee.game_state.players[3].status == PlayerStatus.DEAD_NIGHT

    def test_eliminate_idiot_vote_reveal(self):
        """测试白痴被投票翻牌"""
        referee = Referee(player_count=8)
        player_names = [f"玩家{i}" for i in range(8)]
        referee.init_game(player_names)

        # 给一个玩家设置白痴角色
        referee.game_state.players[3].role = Role(
            name="白痴",
            description="",
            camp=Camp.GOOD,
            role_type=RoleType.IDIOT
        )

        referee.eliminate_player(3, cause="vote")

        # 白痴翻牌不死
        assert referee.game_state.players[3].status == PlayerStatus.ALIVE
        assert referee.game_state.players[3].role.can_vote is False


class TestVoteResult:
    """投票结果测试"""

    def test_judge_vote_result_single(self):
        """测试单一最高票"""
        referee = Referee(player_count=8)
        player_names = [f"玩家{i}" for i in range(8)]
        referee.init_game(player_names)

        referee.game_state.players[3].vote_count = 5
        referee.game_state.players[4].vote_count = 2

        result = referee.judge_vote_result()
        assert result == 3

    def test_judge_vote_result_tie(self):
        """测试平票"""
        referee = Referee(player_count=8)
        player_names = [f"玩家{i}" for i in range(8)]
        referee.init_game(player_names)

        referee.game_state.players[3].vote_count = 5
        referee.game_state.players[4].vote_count = 5

        result = referee.judge_vote_result()
        assert result is None

    def test_judge_vote_result_no_votes(self):
        """测试无人投票"""
        referee = Referee(player_count=8)
        player_names = [f"玩家{i}" for i in range(8)]
        referee.init_game(player_names)

        result = referee.judge_vote_result()
        assert result is None


class TestGetRoleDistribution:
    """角色分发测试"""

    def test_get_role_distribution(self):
        """测试获取角色分布"""
        referee = Referee(player_count=8)
        player_names = [f"玩家{i}" for i in range(8)]
        referee.init_game(player_names)
        referee.distribute_roles()

        distribution = referee.get_role_distribution()

        assert len(distribution) > 0
        total = sum(distribution.values())
        assert total == 8

    def test_wolf_count_in_distribution(self):
        """测试狼人数量在配置范围内"""
        referee = Referee(player_count=8)
        referee.init_game([f"玩家{i}" for i in range(8)])
        dist = referee.get_role_distribution()
        wolf_count = dist.get("狼人", 0)
        assert wolf_count == 3


class TestEdgeCases:
    """边界情况测试"""

    def test_player_count_5(self):
        """测试5人局"""
        referee = Referee(player_count=5)
        player_names = [f"玩家{i}" for i in range(5)]
        referee.init_game(player_names)

        role_counts = referee.get_role_distribution()
        assert sum(role_counts.values()) == 5

    def test_player_count_15(self):
        """测试15人局"""
        referee = Referee(player_count=15)
        player_names = [f"玩家{i}" for i in range(15)]
        referee.init_game(player_names)
        referee.distribute_roles()

        role_counts = referee.get_role_distribution()
        assert sum(role_counts.values()) == 15

    def test_player_count_below_minimum(self):
        """测试低于最小玩家数"""
        referee = Referee(player_count=4)
        player_names = [f"玩家{i}" for i in range(4)]

        # 4人局无法分配角色，init_game会抛出错误
        with pytest.raises(ValueError, match="玩家数量太少"):
            referee.init_game(player_names)

    def test_player_count_above_maximum(self):
        """测试超过最大玩家数"""
        referee = Referee(player_count=20)
        player_names = [f"玩家{i}" for i in range(20)]
        referee.init_game(player_names)
        referee.distribute_roles()

        role_counts = referee.get_role_distribution()
        assert sum(role_counts.values()) == 20
