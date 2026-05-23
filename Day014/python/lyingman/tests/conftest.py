"""Pytest配置和fixtures"""
import pytest
import sys
from pathlib import Path

# 添加项目根目录到Python路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from lying_man.game_state import GameState, Player, PlayerStatus, Role
from lying_man.roles import Camp, RoleType
from lying_man.referee import Referee
from lying_man.game_logic import GameLogic


@pytest.fixture
def game_state():
    """创建基础游戏状态"""
    state = GameState()
    for i in range(8):
        state.players[i] = Player(id=i, name=f"玩家{i+1}")
    return state


@pytest.fixture
def referee():
    """创建裁判实例"""
    return Referee(player_count=8)


@pytest.fixture
def game_logic(game_state):
    """创建游戏逻辑实例"""
    return GameLogic(game_state)


@pytest.fixture
def populated_game(referee):
    """创建已分发角色的游戏"""
    state = referee.init_game([f"玩家{i+1}" for i in range(8)])
    return referee, state


@pytest.fixture
def mock_role():
    """创建模拟角色"""
    return Role(
        name="预言家",
        description="每晚查验一人",
        camp=Camp.GOOD,
        role_type=RoleType.PROPHET
    )
