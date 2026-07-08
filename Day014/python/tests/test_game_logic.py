"""Unit tests for lyingman.game_logic module."""
import pytest
from _test_helpers import roles_mod, game_state_mod, game_logic_mod

Camp = roles_mod.Camp
RoleType = roles_mod.RoleType
Player = game_state_mod.Player
PlayerStatus = game_state_mod.PlayerStatus
Role = game_state_mod.Role
GameState = game_state_mod.GameState
GameLogic = game_logic_mod.GameLogic


def make_role(name, camp, role_type):
    return Role(name=name, description="test", camp=camp, role_type=role_type)


def make_player(pid, name, role_name, camp, role_type, status=PlayerStatus.ALIVE):
    role = make_role(role_name, camp, role_type)
    return Player(id=pid, name=name, role=role, status=status)


def build_game(player_specs):
    gs = GameState()
    for pid, name, role_name, camp, role_type in player_specs:
        gs.players[pid] = make_player(pid, name, role_name, camp, role_type)
    return gs, GameLogic(gs)


class TestRoleChecks:
    def test_is_wolf_role(self):
        _, logic = build_game([])
        assert logic.is_wolf_role(RoleType.WEREWOLF) is True
        assert logic.is_wolf_role(RoleType.WOLF_KING) is True
        assert logic.is_wolf_role(RoleType.VILLAGER) is False
        assert logic.is_wolf_role(None) is False

    def test_is_good_role(self):
        _, logic = build_game([])
        assert logic.is_good_role(RoleType.VILLAGER) is True
        assert logic.is_good_role(RoleType.PROPHET) is True
        assert logic.is_good_role(RoleType.WEREWOLF) is False
        assert logic.is_good_role(None) is False

    def test_get_role_camp(self):
        gs, logic = build_game([
            (1, "w", "狼人", Camp.WOLF, RoleType.WEREWOLF),
        ])
        assert logic.get_role_camp(gs.players[1]) == Camp.WOLF

    def test_get_role_camp_no_role(self):
        gs = GameState()
        gs.players[1] = Player(id=1, name="norole")
        logic = GameLogic(gs)
        assert logic.get_role_camp(gs.players[1]) == Camp.GOOD


class TestAlivePlayerQueries:
    def _setup(self):
        specs = [
            (1, "Wolf1", "狼人", Camp.WOLF, RoleType.WEREWOLF),
            (2, "Wolf2", "狼王", Camp.WOLF, RoleType.WOLF_KING),
            (3, "Prophet", "预言家", Camp.GOOD, RoleType.PROPHET),
            (4, "Witch", "女巫", Camp.GOOD, RoleType.WITCH),
            (5, "Villager", "平民", Camp.GOOD, RoleType.VILLAGER),
            (6, "Hunter", "猎人", Camp.GOOD, RoleType.HUNTER),
        ]
        return build_game(specs)

    def test_get_alive_players(self):
        gs, logic = self._setup()
        assert len(logic.get_alive_players()) == 6

    def test_get_alive_wolves(self):
        gs, logic = self._setup()
        wolves = logic.get_alive_wolves()
        assert len(wolves) == 2

    def test_get_alive_goods(self):
        gs, logic = self._setup()
        goods = logic.get_alive_goods()
        assert len(goods) == 4

    def test_get_alive_gods(self):
        gs, logic = self._setup()
        gods = logic.get_alive_gods()
        god_types = {g.role.role_type for g in gods}
        assert RoleType.PROPHET in god_types
        assert RoleType.WITCH in god_types
        assert RoleType.HUNTER in god_types

    def test_get_alive_villagers(self):
        gs, logic = self._setup()
        villagers = logic.get_alive_villagers()
        assert len(villagers) == 1
        assert villagers[0].role.role_type == RoleType.VILLAGER

    def test_dead_players_excluded(self):
        gs, logic = self._setup()
        gs.players[1].status = PlayerStatus.DEAD_NIGHT
        gs.players[3].status = PlayerStatus.DEAD_DAY
        assert len(logic.get_alive_players()) == 4
        assert len(logic.get_alive_wolves()) == 1
        assert len(logic.get_alive_gods()) == 2


class TestWinConditions:
    def _build_standard_game(self):
        specs = [
            (1, "Wolf1", "狼人", Camp.WOLF, RoleType.WEREWOLF),
            (2, "Wolf2", "狼人", Camp.WOLF, RoleType.WEREWOLF),
            (3, "Prophet", "预言家", Camp.GOOD, RoleType.PROPHET),
            (4, "Witch", "女巫", Camp.GOOD, RoleType.WITCH),
            (5, "Villager", "平民", Camp.GOOD, RoleType.VILLAGER),
        ]
        return build_game(specs)

    def test_no_winner_at_start(self):
        gs, logic = self._build_standard_game()
        assert logic.check_win_condition() is None

    def test_good_wins_all_wolves_dead(self):
        gs, logic = self._build_standard_game()
        gs.players[1].status = PlayerStatus.DEAD_NIGHT
        gs.players[2].status = PlayerStatus.DEAD_DAY
        assert logic.check_win_condition() == "good"

    def test_wolf_wins_all_goods_dead(self):
        gs, logic = self._build_standard_game()
        gs.players[3].status = PlayerStatus.DEAD_NIGHT
        gs.players[4].status = PlayerStatus.DEAD_DAY
        gs.players[5].status = PlayerStatus.DEAD_NIGHT
        assert logic.check_win_condition() == "wolf"

    def test_wolf_wins_all_dead(self):
        gs, logic = self._build_standard_game()
        for p in gs.players.values():
            p.status = PlayerStatus.DEAD_NIGHT
        assert logic.check_win_condition() == "wolf"

    def test_game_continues_with_both_sides_alive(self):
        gs, logic = self._build_standard_game()
        gs.players[1].status = PlayerStatus.DEAD_NIGHT
        gs.players[5].status = PlayerStatus.DEAD_DAY
        assert logic.check_win_condition() is None


class TestWildChildConverted:
    def test_not_converted_if_no_idol(self):
        gs, logic = build_game([
            (1, "WC", "平民", Camp.GOOD, RoleType.VILLAGER),
        ])
        gs.wild_child_id = 1
        assert logic.is_wild_child_converted() is False

    def test_not_converted_if_idol_alive(self):
        gs, logic = build_game([
            (1, "WC", "平民", Camp.GOOD, RoleType.VILLAGER),
            (2, "Idol", "平民", Camp.GOOD, RoleType.VILLAGER),
        ])
        gs.wild_child_id = 1
        gs.wild_child_idol = 2
        assert logic.is_wild_child_converted() is False

    def test_converted_if_idol_dead(self):
        gs, logic = build_game([
            (1, "WC", "平民", Camp.GOOD, RoleType.VILLAGER),
            (2, "Idol", "平民", Camp.GOOD, RoleType.VILLAGER),
        ])
        gs.wild_child_id = 1
        gs.wild_child_idol = 2
        gs.players[2].status = PlayerStatus.DEAD_NIGHT
        assert logic.is_wild_child_converted() is True


class TestCursed:
    def test_is_cursed(self):
        gs, logic = build_game([
            (1, "p1", "平民", Camp.GOOD, RoleType.VILLAGER),
        ])
        assert logic.is_cursed(1) is False
        gs.flutist_charmed_ids.append(1)
        assert logic.is_cursed(1) is True
