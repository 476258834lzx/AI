"""Unit tests for lyingman.config_loader module."""
import pytest
from _test_helpers import config_loader_mod

_get_default_config = config_loader_mod._get_default_config
get_role_configs = config_loader_mod.get_role_configs
get_special_wolf_replace_count = config_loader_mod.get_special_wolf_replace_count
get_special_wolf_pool = config_loader_mod.get_special_wolf_pool
get_neutral_role_pool = config_loader_mod.get_neutral_role_pool
reload_config = config_loader_mod.reload_config


@pytest.fixture(autouse=True)
def clear_cache():
    reload_config()
    yield
    reload_config()


class TestDefaultConfig:
    def test_has_configs_key(self):
        config = _get_default_config()
        assert "configs" in config

    def test_player_counts_5_to_15(self):
        config = _get_default_config()
        for count in range(5, 16):
            assert count in config["configs"], f"Missing config for {count} players"

    def test_each_config_has_wolf_and_good(self):
        config = _get_default_config()
        for count, cfg in config["configs"].items():
            assert "wolf" in cfg
            assert "good" in cfg

    def test_total_roles_match_player_count(self):
        config = _get_default_config()
        for count, cfg in config["configs"].items():
            total = len(cfg["wolf"]) + len(cfg["good"]) + len(cfg.get("neutral", []))
            assert total == count, f"Player count {count}: expected {count} roles, got {total}"

    def test_special_wolf_replace(self):
        config = _get_default_config()
        assert "special_wolf_replace" in config
        assert isinstance(config["special_wolf_replace"], dict)

    def test_special_wolf_pool(self):
        config = _get_default_config()
        pool = config["special_wolf_pool"]
        assert "wolf_king" in pool
        assert "white_wolf_king" in pool

    def test_neutral_role_pool(self):
        config = _get_default_config()
        pool = config["neutral_role_pool"]
        assert "cupid" in pool
        assert "flutist" in pool


class TestGetRoleConfigs:
    def test_exact_match(self):
        for count in range(5, 16):
            cfg = get_role_configs(count)
            assert cfg is not None
            assert "wolf" in cfg

    def test_below_minimum_returns_none(self):
        assert get_role_configs(4) is None
        assert get_role_configs(0) is None

    def test_above_maximum_uses_15(self):
        cfg_15 = get_role_configs(15)
        cfg_20 = get_role_configs(20)
        assert cfg_15 == cfg_20

    def test_returns_wolf_list(self):
        cfg = get_role_configs(9)
        assert isinstance(cfg["wolf"], list)
        assert len(cfg["wolf"]) > 0


class TestGetSpecialWolfReplaceCount:
    def test_known_counts(self):
        assert get_special_wolf_replace_count(9) == 1
        assert get_special_wolf_replace_count(12) == 2
        assert get_special_wolf_replace_count(15) == 3

    def test_unknown_count_returns_zero(self):
        assert get_special_wolf_replace_count(5) == 0
        assert get_special_wolf_replace_count(100) == 0


class TestGetSpecialWolfPool:
    def test_returns_list(self):
        pool = get_special_wolf_pool()
        assert isinstance(pool, list)
        assert len(pool) > 0

    def test_contains_expected_roles(self):
        pool = get_special_wolf_pool()
        assert "wolf_king" in pool


class TestGetNeutralRolePool:
    def test_returns_list(self):
        pool = get_neutral_role_pool()
        assert isinstance(pool, list)
        assert len(pool) > 0

    def test_contains_expected_roles(self):
        pool = get_neutral_role_pool()
        assert "cupid" in pool
        assert "flutist" in pool
