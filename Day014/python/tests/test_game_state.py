"""Unit tests for lyingman.game_state module."""
import pytest
from _test_helpers import roles_mod, game_state_mod

Camp = roles_mod.Camp
RoleType = roles_mod.RoleType

PlayerStatus = game_state_mod.PlayerStatus
GamePhase = game_state_mod.GamePhase
RoundPhase = game_state_mod.RoundPhase
NightPhase = game_state_mod.NightPhase
Role = game_state_mod.Role
Player = game_state_mod.Player
NightState = game_state_mod.NightState
DayState = game_state_mod.DayState
PlayerState = game_state_mod.PlayerState
GameState = game_state_mod.GameState


# ---- Helpers ----

def make_role(name="平民", camp=Camp.GOOD, role_type=RoleType.VILLAGER):
    return Role(name=name, description="test", camp=camp, role_type=role_type)


def make_player(pid, name="player", role=None, status=PlayerStatus.ALIVE):
    p = Player(id=pid, name=name, status=status)
    if role:
        p.role = role
    return p


# ---- Role tests ----

class TestRole:
    def test_is_wolf_by_role_type(self):
        role = make_role("狼人", Camp.WOLF, RoleType.WEREWOLF)
        assert role.is_wolf() is True

    def test_is_wolf_fallback_by_name(self):
        role = Role(name="狼人", description="test", camp=Camp.WOLF, role_type=None)
        assert role.is_wolf() is True

    def test_is_not_wolf(self):
        role = make_role("平民", Camp.GOOD, RoleType.VILLAGER)
        assert role.is_wolf() is False

    def test_bear_is_not_wolf_by_name_fallback(self):
        role = Role(name="熊", description="test", camp=Camp.NEUTRAL, role_type=None)
        assert role.is_wolf() is False

    def test_is_god_by_role_type(self):
        for rt in [RoleType.PROPHET, RoleType.WITCH, RoleType.HUNTER, RoleType.GUARDIAN, RoleType.KNIGHT]:
            role = make_role(rt.value, Camp.GOOD, rt)
            assert role.is_god() is True

    def test_villager_is_not_god(self):
        role = make_role("平民", Camp.GOOD, RoleType.VILLAGER)
        assert role.is_god() is False

    def test_is_god_fallback_by_name(self):
        for name in ["预言家", "女巫", "猎人", "守卫", "骑士"]:
            role = Role(name=name, description="test", role_type=None)
            assert role.is_god() is True

    def test_to_dict(self):
        role = make_role("预言家", Camp.GOOD, RoleType.PROPHET)
        d = role.to_dict()
        assert d["name"] == "预言家"
        assert d["can_vote"] is True
        assert d["can_be_sheriff"] is True


# ---- Player tests ----

class TestPlayer:
    def test_is_alive(self):
        p = make_player(1)
        assert p.is_alive() is True

    def test_is_not_alive(self):
        p = make_player(1, status=PlayerStatus.DEAD_NIGHT)
        assert p.is_alive() is False

    def test_can_vote_alive_with_role(self):
        p = make_player(1, role=make_role())
        assert p.can_vote() is True

    def test_cannot_vote_dead(self):
        p = make_player(1, role=make_role(), status=PlayerStatus.DEAD_DAY)
        assert p.can_vote() is False

    def test_cannot_vote_cursed(self):
        p = make_player(1, role=make_role())
        p.is_cursed = True
        assert p.can_vote() is False

    def test_cannot_vote_no_role(self):
        p = make_player(1)
        assert not p.can_vote()

    def test_to_dict_with_role(self):
        p = make_player(1, name="Alice", role=make_role("预言家"))
        d = p.to_dict()
        assert d["id"] == 1
        assert d["name"] == "Alice"
        assert d["role"] == "预言家"

    def test_to_dict_hide_role(self):
        p = make_player(1, name="Alice", role=make_role("预言家"))
        d = p.to_dict(hide_role=True)
        assert "role" not in d


# ---- NightState tests ----

class TestNightState:
    def test_reset_clears_temporary_state(self):
        ns = NightState()
        ns.wolf_kill_target = 3
        ns.wolf_consensus_target = 5
        ns.wolf_awaiting_confirm = [1, 2]
        ns.hunter_shoot_target = 4
        ns.wolf_beauty_charm_target = 6
        ns.evil_knight_checked_by = 7
        ns.bear_roared_today = True
        ns.revives = [1]
        ns.flutist_charmed_ids = [2, 3]

        ns.reset()

        assert ns.wolf_kill_target is None
        assert ns.wolf_consensus_target is None
        assert ns.wolf_awaiting_confirm == []
        assert ns.hunter_shoot_target is None
        assert ns.wolf_beauty_charm_target is None
        assert ns.evil_knight_checked_by is None
        assert ns.bear_roared_today is False
        assert ns.revives == []
        assert ns.flutist_charmed_ids == []

    def test_reset_preserves_permanent_state(self):
        ns = NightState()
        ns.witch_heal_used = True
        ns.witch_poison_used = True
        ns.guardian_last_protect = 5

        ns.reset()

        assert ns.witch_heal_used is True
        assert ns.witch_poison_used is True
        assert ns.guardian_last_protect == 5


# ---- DayState tests ----

class TestDayState:
    def test_reset(self):
        ds = DayState()
        ds.sheriff_candidate_ids = [1, 2, 3]
        ds.sheriff_votes = {1: 2, 3: 2}
        ds.vote_records = [{"voter": 1, "target": 2}]
        ds.last_words = "goodbye"
        ds.speech_order = [1, 2, 3]
        ds.speech_clockwise = True
        ds.alive_at_day_start = [1, 2, 3]

        ds.reset()

        assert ds.sheriff_candidate_ids == []
        assert ds.sheriff_votes == {}
        assert ds.vote_records == []
        assert ds.last_words == ""
        assert ds.speech_order == []
        assert ds.speech_clockwise is None
        assert ds.alive_at_day_start == []


# ---- PlayerState tests ----

class TestPlayerState:
    def test_from_player(self):
        role = make_role("预言家", Camp.GOOD, RoleType.PROPHET)
        player = make_player(1, name="Alice", role=role)
        player.is_sheriff = True
        player.is_cursed = True

        ps = PlayerState.from_player(player)
        assert ps.id == 1
        assert ps.name == "Alice"
        assert ps.role.name == "预言家"
        assert ps.is_sheriff is True
        assert ps.is_cursed is True

    def test_is_alive(self):
        ps = PlayerState(id=1, name="test")
        assert ps.is_alive() is True
        ps.status = PlayerStatus.DEAD_NIGHT
        assert ps.is_alive() is False

    def test_can_vote(self):
        ps = PlayerState(id=1, name="test", role=make_role())
        assert ps.can_vote() is True
        ps.is_cursed = True
        assert ps.can_vote() is False

    def test_to_dict(self):
        ps = PlayerState(id=1, name="test", role=make_role("猎人"))
        d = ps.to_dict()
        assert d["role"] == "猎人"
        d_hidden = ps.to_dict(hide_role=True)
        assert "role" not in d_hidden


# ---- GameState tests ----

class TestGameState:
    def _make_game_state(self):
        gs = GameState()
        wolf_role = make_role("狼人", Camp.WOLF, RoleType.WEREWOLF)
        good_role = make_role("平民", Camp.GOOD, RoleType.VILLAGER)
        prophet_role = make_role("预言家", Camp.GOOD, RoleType.PROPHET)

        gs.players = {
            1: make_player(1, "Wolf1", wolf_role),
            2: make_player(2, "Wolf2", wolf_role),
            3: make_player(3, "Villager1", good_role),
            4: make_player(4, "Prophet", prophet_role),
            5: make_player(5, "Villager2", good_role),
        }
        return gs

    def test_get_alive_players(self):
        gs = self._make_game_state()
        assert len(gs.get_alive_players()) == 5
        gs.players[1].status = PlayerStatus.DEAD_NIGHT
        assert len(gs.get_alive_players()) == 4

    def test_get_players_by_camp(self):
        gs = self._make_game_state()
        wolves = gs.get_players_by_camp("wolf")
        assert len(wolves) == 2
        goods = gs.get_players_by_camp("good")
        assert len(goods) == 3

    def test_get_wolves_and_goods(self):
        gs = self._make_game_state()
        assert len(gs.get_wolves()) == 2
        assert len(gs.get_goods()) == 3

    def test_set_and_get_lovers(self):
        gs = self._make_game_state()
        gs.set_lovers(1, 3)
        assert gs.get_lover(1) == 3
        assert gs.get_lover(3) == 1
        assert gs.is_lover(1, 3) is True
        assert gs.is_lover(3, 1) is True
        assert gs.is_lover(1, 2) is False

    def test_get_lover_returns_none_for_unlinked(self):
        gs = self._make_game_state()
        assert gs.get_lover(1) is None

    def test_get_love_type_wolf_wolf(self):
        gs = self._make_game_state()
        gs.set_lovers(1, 2)
        assert gs.get_love_type(1) == "狼狼链"

    def test_get_love_type_good_good(self):
        gs = self._make_game_state()
        gs.set_lovers(3, 4)
        assert gs.get_love_type(3) == "人人链"

    def test_get_love_type_wolf_good(self):
        gs = self._make_game_state()
        gs.set_lovers(1, 3)
        assert gs.get_love_type(1) == "人狼链"

    def test_is_wolf_role_method(self):
        gs = self._make_game_state()
        assert gs._is_wolf_role("狼人") is True
        assert gs._is_wolf_role("狼王") is True
        assert gs._is_wolf_role("平民") is False
        assert gs._is_wolf_role("") is False

    def test_advance_to_night_preserves_permanent(self):
        gs = self._make_game_state()
        gs.night_state.witch_heal_used = True
        gs.night_state.witch_poison_used = True
        gs.night_state.guardian_last_protect = 3
        gs.night_state.wolf_kill_target = 5

        gs.advance_to_night()

        assert gs.night_state.witch_heal_used is True
        assert gs.night_state.witch_poison_used is True
        assert gs.night_state.guardian_last_protect == 3
        assert gs.night_state.wolf_kill_target is None

    def test_advance_to_day_preserves_sheriff(self):
        gs = self._make_game_state()
        gs.day_state.sheriff_id = 4
        gs.sheriff_election_done = True
        gs.set_lovers(1, 3)

        gs.advance_to_day()

        assert gs.day_state.sheriff_id == 4
        assert gs.sheriff_election_done is True
        assert gs.lovers == {1: 3, 3: 1}

    def test_property_proxies(self):
        gs = self._make_game_state()
        gs.wolf_kill_target = 3
        assert gs.night_state.wolf_kill_target == 3
        assert gs.wolf_kill_target == 3

        gs.sheriff_id = 4
        assert gs.day_state.sheriff_id == 4
        assert gs.sheriff_id == 4

        gs.witch_heal_used = True
        assert gs.night_state.witch_heal_used is True

    def test_is_wild_child_converted(self):
        gs = self._make_game_state()
        assert gs.is_wild_child_converted() is False

        gs.wild_child_id = 3
        gs.wild_child_idol = 4
        assert gs.is_wild_child_converted() is False

        gs.players[4].status = PlayerStatus.DEAD_NIGHT
        assert gs.is_wild_child_converted() is True

    def test_is_cursed(self):
        gs = self._make_game_state()
        assert gs.is_cursed(1) is False
        gs.flutist_charmed_ids.append(1)
        assert gs.is_cursed(1) is True

    def test_is_couple_wolf_human(self):
        gs = self._make_game_state()
        assert gs.is_couple_wolf_human() is False
        gs.love_chain_type = "人狼链"
        assert gs.is_couple_wolf_human() is True


# ---- Enum value tests ----

class TestEnums:
    def test_player_status_values(self):
        assert PlayerStatus.ALIVE.value == "alive"
        assert PlayerStatus.DEAD_NIGHT.value == "dead_night"
        assert PlayerStatus.DEAD_DAY.value == "dead_day"

    def test_game_phase_values(self):
        assert GamePhase.NOT_START.value == "not_start"
        assert GamePhase.DAY.value == "day"
        assert GamePhase.NIGHT.value == "night"
        assert GamePhase.END.value == "end"

    def test_night_phase_ordering(self):
        phases = list(NightPhase)
        phase_names = [p.value for p in phases]
        assert "wolf_discuss" in phase_names
        assert "wolf_kill" in phase_names
        assert "seer_check" in phase_names
