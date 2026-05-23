"""god模块测试"""
import pytest
from lying_man.god import God
from lying_man.game_state import GameState, Player, Role, RoundPhase, PlayerStatus
from lying_man.roles import RoleType, Camp


@pytest.fixture
def game_state():
    """创建测试用游戏状态"""
    players = {
        0: Player(id=0, name="玩家0", role=Role(name="狼人", description="", camp=Camp.WOLF, role_type=RoleType.WEREWOLF)),
        1: Player(id=1, name="玩家1", role=Role(name="预言家", description="", camp=Camp.GOOD, role_type=RoleType.PROPHET)),
        2: Player(id=2, name="玩家2", role=Role(name="女巫", description="", camp=Camp.GOOD, role_type=RoleType.WITCH)),
        3: Player(id=3, name="玩家3", role=Role(name="平民", description="", camp=Camp.GOOD, role_type=RoleType.VILLAGER)),
        4: Player(id=4, name="玩家4", role=Role(name="猎人", description="", camp=Camp.GOOD, role_type=RoleType.HUNTER, can_shoot_on_death=True)),
        5: Player(id=5, name="玩家5", role=Role(name="守卫", description="", camp=Camp.GOOD, role_type=RoleType.GUARDIAN)),
        6: Player(id=6, name="玩家6", role=Role(name="恶灵骑士", description="", camp=Camp.WOLF, role_type=RoleType.EVIL_KNIGHT)),
    }
    return GameState(players=players, current_day=1)


@pytest.fixture
def god(game_state):
    """创建God实例"""
    return God(game_state)


class TestGodInitialization:
    """God初始化测试"""

    def test_god_init(self, game_state):
        """测试God初始化"""
        god = God(game_state)
        assert god.game_state is game_state
        assert god.current_round is None


class TestRoundManagement:
    """回合管理测试"""

    def test_start_new_round(self, god, game_state):
        """测试开启新回合"""
        round_obj = god.start_new_round(RoundPhase.DAY_START)
        assert round_obj is not None
        assert round_obj.day == 1
        assert round_obj.phase == RoundPhase.DAY_START
        assert god.current_round == round_obj

    def test_start_day(self, god, game_state):
        """测试开启白天"""
        # 第一天不递增（初始化时已是第1天）
        game_state.current_day = 1
        god.start_new_round(RoundPhase.DAY_START)
        god.add_to_history()
        round_obj = god.start_day()
        assert game_state.current_day == 1  # 第一天保持不变
        assert round_obj.day == 1

        # 第二天才递增
        game_state.current_day = 2
        god.start_new_round(RoundPhase.DAY_START)
        god.add_to_history()
        round_obj = god.start_day()
        assert game_state.current_day == 3
        assert round_obj.day == 3

    def test_start_night(self, god, game_state):
        """测试开启夜晚"""
        round_obj = god.start_night()
        assert round_obj.phase == RoundPhase.NIGHT_START


class TestNightSettle:
    """夜晚结算测试"""

    def test_night_settle_basic(self, god, game_state):
        """测试基础夜晚结算"""
        game_state.wolf_kill_target = 3
        god.start_new_round(RoundPhase.NIGHT_START)
        deaths = god.night_settle()
        assert 3 in deaths
        assert game_state.players[3].status == PlayerStatus.DEAD_NIGHT

    def test_night_settle_guardian_protect(self, god, game_state):
        """测试守卫保护"""
        game_state.wolf_kill_target = 3
        game_state.players[3].is_protected = True
        god.start_new_round(RoundPhase.NIGHT_START)
        deaths = god.night_settle()
        assert 3 not in deaths
        assert game_state.players[3].status == PlayerStatus.ALIVE

    def test_night_settle_witch_heal(self, god, game_state):
        """测试女巫救人"""
        game_state.wolf_kill_target = 3
        game_state.revives.append(3)
        game_state.witch_heal_used = True
        god.start_new_round(RoundPhase.NIGHT_START)
        deaths = god.night_settle()
        assert 3 not in deaths

    def test_night_settle_witch_poison(self, god, game_state):
        """测试女巫毒人"""
        game_state.players[3].is_poisoned = True
        god.start_new_round(RoundPhase.NIGHT_START)
        deaths = god.night_settle()
        assert 3 in deaths
        assert game_state.players[3].status == PlayerStatus.DEAD_NIGHT

    def test_night_settle_evil_knight_immune_wolf(self, god, game_state):
        """测试恶灵骑士免疫狼刀"""
        game_state.wolf_kill_target = 6  # 恶灵骑士
        god.start_new_round(RoundPhase.NIGHT_START)
        deaths = god.night_settle()
        assert 6 not in deaths
        assert game_state.players[6].status == PlayerStatus.ALIVE

    def test_night_settle_evil_knight_counter_seer(self, god, game_state):
        """测试恶灵骑士反伤预言家"""
        game_state.seer_check_result = {"target_id": 6, "seer_id": 1}  # 查验恶灵骑士
        game_state.players[1].role.role_type = RoleType.PROPHET
        game_state.players[6].role.role_type = RoleType.EVIL_KNIGHT
        game_state.players[6].role.name = "恶灵骑士"
        god.start_new_round(RoundPhase.NIGHT_START)
        deaths = god.night_settle()
        assert 1 in deaths  # 预言家被反伤死亡
        # evil_knight_checked_by 会在 night_settle 结束时被重置为 None

    def test_night_settle_evil_knight_poison_kills_witch(self, god, game_state):
        """测试恶灵骑士被毒反伤女巫"""
        game_state.players[6].role.role_type = RoleType.EVIL_KNIGHT
        game_state.players[6].role.name = "恶灵骑士"
        game_state.players[6].is_poisoned = True  # 毒恶灵骑士
        game_state.witch_poison_used = True
        god.start_new_round(RoundPhase.NIGHT_START)
        deaths = god.night_settle()
        assert 2 in deaths  # 女巫死亡
        # evil_knight_poisoned_by 会在 night_settle 结束时被重置为 None

    def test_night_settle_hunter_shoot(self, god, game_state):
        """测试猎人死亡时开枪"""
        game_state.wolf_kill_target = 4  # 猎人
        game_state.players[4].role.can_shoot_on_death = True

        def mock_hunter_callback(hunter_id, candidates):
            return candidates[0] if candidates else None

        god.start_new_round(RoundPhase.NIGHT_START)
        deaths = god.night_settle(hunter_callback=mock_hunter_callback)
        assert 4 in deaths
        assert 0 in deaths  # 猎人开枪带走狼人

    def test_night_settle_hunter_poisoned_no_shoot(self, god, game_state):
        """测试猎人被毒不能开枪"""
        game_state.wolf_kill_target = 4  # 猎人
        game_state.players[4].role.can_shoot_on_death = True
        game_state.players[4].is_poisoned = True

        def mock_hunter_callback(hunter_id, candidates):
            return candidates[0] if candidates else None

        god.start_new_round(RoundPhase.NIGHT_START)
        deaths = god.night_settle(hunter_callback=mock_hunter_callback)
        assert 4 in deaths
        assert len(deaths) == 1  # 猎人没有开枪带走任何人

    def test_night_settle_couple_die_together(self, god, game_state):
        """测试情侣殉情"""
        game_state.wolf_kill_target = 1  # 预言家
        game_state.set_lovers(1, 3)  # 预言家和平民是情侣
        god.start_new_round(RoundPhase.NIGHT_START)
        deaths = god.night_settle()
        assert 1 in deaths
        assert 3 in deaths  # 情侣殉情

    def test_night_settle_no_death(self, god, game_state):
        """测试无死亡"""
        god.start_new_round(RoundPhase.NIGHT_START)
        deaths = god.night_settle()
        assert deaths == []


class TestActionRecording:
    """动作记录测试"""

    def test_record_action(self, god, game_state):
        """测试记录夜间动作"""
        from lying_man.game_state import NightPhase
        god.start_new_round(RoundPhase.NIGHT_START)
        god.record_action(NightPhase.WOLF_KILL, actor_id=0, target_id=3, result="刀杀", success=True)
        assert len(god.current_round.actions) == 1
        assert god.current_round.actions[0].actor_id == 0
        assert god.current_round.actions[0].target_id == 3

    def test_record_day_action(self, god, game_state):
        """测试记录白天动作"""
        god.start_new_round(RoundPhase.DAY_SPEECH)
        god.record_day_action(speaker_id=1, content="我是预言家", players={})
        assert len(god.current_round.actions) == 1


class TestNightPhaseOrder:
    """夜间阶段顺序测试"""

    def test_get_night_action_order(self, god):
        """测试夜间动作顺序"""
        from lying_man.game_state import NightPhase
        order = god.get_night_action_order()
        assert len(order) == 7
        assert order[0][0] == NightPhase.WOLF_DISCUSS
        assert order[1][0] == NightPhase.WOLF_KILL


class TestFindRoles:
    """查找角色测试"""

    def test_find_witch(self, god, game_state):
        """测试查找女巫"""
        witch_id = god._find_witch_id()
        assert witch_id == 2

    def test_find_witch_dead(self, god, game_state):
        """测试女巫死亡后查找"""
        game_state.players[2].status = PlayerStatus.DEAD_NIGHT
        witch_id = god._find_witch_id()
        assert witch_id is None


class TestCoupleDeath:
    """情侣殉情测试"""

    def test_handle_couple_death_wolf_human(self, god, game_state):
        """测试人狼链殉情"""
        game_state.set_lovers(0, 3)  # 狼人和平民是情侣
        game_state.love_chain_type = "人狼链"
        deaths = [0]
        god.start_new_round(RoundPhase.NIGHT_START)
        god._handle_couple_death(deaths)
        assert 3 in deaths

    def test_handle_couple_death_human_human(self, god, game_state):
        """测试人人链殉情"""
        game_state.set_lovers(3, 4)  # 平民和猎人是情侣
        deaths = [3]
        god.start_new_round(RoundPhase.NIGHT_START)
        god._handle_couple_death(deaths)
        assert 4 in deaths

    def test_handle_couple_death_no_couple(self, god, game_state):
        """测试无情侣时不殉情"""
        deaths = [3]
        god.start_new_round(RoundPhase.NIGHT_START)
        god._handle_couple_death(deaths)
        assert len(deaths) == 1  # 没有额外死亡


class TestHistory:
    """历史记录测试"""

    def test_add_to_history(self, god, game_state):
        """测试添加到历史"""
        god.start_new_round(RoundPhase.DAY_START)
        god.add_to_history()
        assert len(game_state.round_history) == 1
        assert god.current_round is None

    def test_get_full_history(self, god, game_state):
        """测试获取完整历史"""
        god.start_new_round(RoundPhase.DAY_START)
        god.add_to_history()
        history = god.get_full_history()
        assert len(history) == 1
        assert history[0]["day"] == 1

    def test_get_round_summary(self, god, game_state):
        """测试获取回合摘要"""
        god.start_new_round(RoundPhase.DAY_START)
        god.current_round.deaths = [3]
        summary = god.get_round_summary()
        assert "第1天" in summary
        assert "死亡" in summary
        assert "平民" in summary or "玩家3" in summary


class TestSpeechOrder:
    """发言顺序测试"""

    def test_get_speech_order_no_sheriff(self, god, game_state):
        """测试无警长时发言顺序"""
        order = god.get_speech_order()
        assert len(order) == 7
        assert 0 in order

    def test_get_speech_order_with_sheriff(self, god, game_state):
        """测试有警长时发言顺序"""
        game_state.sheriff_id = 1
        order = god.get_speech_order()
        assert order[0] == 1  # 警长优先

    def test_get_speech_order_dead_sheriff(self, god, game_state):
        """测试警长死亡后发言顺序"""
        game_state.sheriff_id = 0
        game_state.players[0].status = PlayerStatus.DEAD_NIGHT
        order = god.get_speech_order()
        assert 0 not in order


class TestResetState:
    """状态重置测试"""

    def test_reset_after_night(self, god, game_state):
        """测试夜晚结算后状态重置"""
        game_state.wolf_kill_target = 3
        game_state.wolf_discuss_proposals[0] = 3
        game_state.wolf_consensus_target = 3
        game_state.players[3].is_protected = True
        game_state.players[3].is_poisoned = True
        game_state.players[3].vote_count = 5

        god.start_new_round(RoundPhase.NIGHT_START)
        god.night_settle()

        assert game_state.wolf_kill_target is None
        assert game_state.wolf_consensus_target is None
        assert game_state.players[3].is_protected is False
        assert game_state.players[3].is_poisoned is False
        assert game_state.players[3].vote_count == 0
