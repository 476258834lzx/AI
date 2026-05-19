"""配置加载器 - 从YAML文件加载角色配置"""
import os
import yaml
from typing import Dict, List, Optional
from functools import lru_cache


CONFIG_PATH = os.path.join(os.path.dirname(__file__), "role_config.yaml")


@lru_cache(maxsize=1)
def load_role_config() -> dict:
    """加载角色配置文件（带缓存）"""
    if not os.path.exists(CONFIG_PATH):
        # 返回默认配置
        return _get_default_config()

    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _get_default_config() -> dict:
    """获取默认配置（当YAML文件不存在时）"""
    return {
        "configs": {
            5: {"wolf": ["werewolf"], "good": ["prophet", "witch", "villager", "villager"], "neutral": []},
            6: {"wolf": ["werewolf", "werewolf"], "good": ["prophet", "witch", "villager", "villager"], "neutral": []},
            7: {"wolf": ["werewolf", "werewolf", "werewolf"], "good": ["prophet", "witch", "hunter", "villager"], "neutral": []},
            8: {"wolf": ["werewolf", "werewolf", "werewolf"], "good": ["prophet", "witch", "hunter", "guardian", "villager"], "neutral": []},
            9: {"wolf": ["werewolf", "werewolf", "werewolf"], "good": ["prophet", "witch", "hunter", "guardian", "villager"], "neutral": ["cupid"]},
            10: {"wolf": ["werewolf", "werewolf", "werewolf", "werewolf"], "good": ["prophet", "witch", "hunter", "guardian", "villager"], "neutral": ["cupid"]},
            11: {"wolf": ["werewolf", "werewolf", "werewolf", "werewolf"], "good": ["prophet", "witch", "hunter", "guardian", "villager", "villager"], "neutral": ["cupid"]},
            12: {"wolf": ["werewolf", "werewolf", "werewolf", "werewolf"], "good": ["prophet", "witch", "hunter", "guardian", "villager", "villager"], "neutral": ["cupid", "flutist"]},
            13: {"wolf": ["werewolf", "werewolf", "werewolf", "werewolf", "werewolf"], "good": ["prophet", "witch", "hunter", "guardian", "idiot", "villager", "villager"], "neutral": ["cupid"]},
            14: {"wolf": ["werewolf", "werewolf", "werewolf", "werewolf", "werewolf"], "good": ["prophet", "witch", "hunter", "guardian", "idiot", "villager", "villager", "villager"], "neutral": ["cupid"]},
            15: {"wolf": ["werewolf", "werewolf", "werewolf", "werewolf", "werewolf"], "good": ["prophet", "witch", "hunter", "guardian", "idiot", "knight", "villager", "villager"], "neutral": ["cupid", "flutist"]},
        },
        "special_wolf_replace": {9: 1, 10: 1, 11: 2, 12: 2, 13: 2, 14: 3, 15: 3},
        "special_wolf_pool": ["wolf_king", "white_wolf_king", "wolf_beauty", "evil_knight"],
        "neutral_role_pool": ["cupid", "flutist", "wild_child", "fox", "bear"],
    }


def get_role_configs(player_count: int) -> Optional[dict]:
    """获取指定人数的角色配置"""
    config = load_role_config()
    configs = config.get("configs", {})

    # 精确匹配
    if player_count in configs:
        return configs[player_count]

    # 边界情况
    if player_count < 5:
        return None
    if player_count > 15:
        # 使用最大配置
        return configs.get(15)

    return configs.get(8)  # 默认8人


def get_special_wolf_replace_count(player_count: int) -> int:
    """获取特殊狼人替换数量"""
    config = load_role_config()
    return config.get("special_wolf_replace", {}).get(player_count, 0)


def get_special_wolf_pool() -> List[str]:
    """获取特殊狼人池"""
    config = load_role_config()
    return config.get("special_wolf_pool", [])


def get_neutral_role_pool() -> List[str]:
    """获取中立角色池"""
    config = load_role_config()
    return config.get("neutral_role_pool", [])


def reload_config():
    """重新加载配置（清除缓存）"""
    load_role_config.cache_clear()
