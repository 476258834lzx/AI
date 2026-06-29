"""Unit tests for lyingman.roles module."""
import pytest
from _test_helpers import roles_mod

Camp = roles_mod.Camp
RoleType = roles_mod.RoleType
WOLF_ROLE_TYPES = roles_mod.WOLF_ROLE_TYPES
GOD_ROLE_TYPES = roles_mod.GOD_ROLE_TYPES
GOOD_ROLE_TYPES = roles_mod.GOOD_ROLE_TYPES
NEUTRAL_ROLE_TYPES = roles_mod.NEUTRAL_ROLE_TYPES
ROLE_DISPLAY_NAMES = roles_mod.ROLE_DISPLAY_NAMES


class TestCamp:
    def test_camp_values(self):
        assert Camp.GOOD.value == "good"
        assert Camp.WOLF.value == "wolf"
        assert Camp.NEUTRAL.value == "neutral"

    def test_camp_members(self):
        assert len(Camp) == 3


class TestRoleType:
    def test_good_roles_camp(self):
        good_roles = [
            RoleType.VILLAGER, RoleType.PROPHET, RoleType.WITCH,
            RoleType.HUNTER, RoleType.IDIOT, RoleType.GUARDIAN, RoleType.KNIGHT,
        ]
        for role in good_roles:
            assert role.get_camp() == Camp.GOOD, f"{role} should be GOOD"
            assert role.is_good() is True
            assert role.is_wolf() is False
            assert role.is_neutral() is False

    def test_wolf_roles_camp(self):
        wolf_roles = [
            RoleType.WEREWOLF, RoleType.WOLF_KING, RoleType.WHITE_WOLF_KING,
            RoleType.WOLF_BEAUTY, RoleType.EVIL_KNIGHT,
        ]
        for role in wolf_roles:
            assert role.get_camp() == Camp.WOLF, f"{role} should be WOLF"
            assert role.is_wolf() is True
            assert role.is_good() is False

    def test_neutral_roles_camp(self):
        neutral_roles = [
            RoleType.CUPID, RoleType.WILD_CHILD, RoleType.FLUTIST,
            RoleType.FOX, RoleType.BEAR, RoleType.BLOOD_MOON,
        ]
        for role in neutral_roles:
            assert role.get_camp() == Camp.NEUTRAL, f"{role} should be NEUTRAL"
            assert role.is_neutral() is True
            assert role.is_good() is False
            assert role.is_wolf() is False

    def test_role_type_sets_match_enum(self):
        all_wolf = {r for r in RoleType if r.is_wolf()}
        assert all_wolf == WOLF_ROLE_TYPES

        all_good = {r for r in RoleType if r.is_good()}
        assert all_good == GOOD_ROLE_TYPES

        all_neutral = {r for r in RoleType if r.is_neutral()}
        assert all_neutral == NEUTRAL_ROLE_TYPES

    def test_god_role_types_subset_of_good(self):
        assert GOD_ROLE_TYPES.issubset(GOOD_ROLE_TYPES)
        assert RoleType.VILLAGER not in GOD_ROLE_TYPES

    def test_display_names_cover_all_roles(self):
        for role_type in RoleType:
            assert role_type in ROLE_DISPLAY_NAMES, f"Missing display name for {role_type}"

    def test_display_names_are_nonempty_strings(self):
        for role_type, name in ROLE_DISPLAY_NAMES.items():
            assert isinstance(name, str) and len(name) > 0
