"""狼人战术分工系统测试"""
import pytest
from lying_man.wolf_strategy import (
    assign_wolf_strategy,
    get_day_task_prompt,
    get_night_role_prompt,
    SPEECH_STYLE_ASSIGNMENTS,
    ROLE_ASSIGNMENTS,
)
from lying_man.roles import RoleType


class TestAssignWolfStrategy:
    """狼人策略分配测试"""

    def test_role_white_wolf_king_priority(self):
        """测试白狼王角色优先级最高"""
        result = assign_wolf_strategy(
            player_id=1,
            role_type=RoleType.WHITE_WOLF_KING,
            speech_style="rational",
            current_day=1,
            existing_assignments={}
        )
        assert result["day_task"] == "bluff"
        assert result["night_role"] == "saboteur"

    def test_role_wolf_king(self):
        """测试狼王分配"""
        result = assign_wolf_strategy(
            player_id=1,
            role_type=RoleType.WOLF_KING,
            speech_style="agitation",
            current_day=1,
            existing_assignments={}
        )
        assert result["day_task"] == "bluff"
        assert result["night_role"] == "leader"

    def test_role_wolf_beauty(self):
        """测试狼美人分配"""
        result = assign_wolf_strategy(
            player_id=1,
            role_type=RoleType.WOLF_BEAUTY,
            speech_style="performance",
            current_day=1,
            existing_assignments={}
        )
        assert result["day_task"] == "hook"
        assert result["night_role"] == "supporter"

    def test_role_evil_knight(self):
        """测试恶灵骑士分配"""
        result = assign_wolf_strategy(
            player_id=1,
            role_type=RoleType.EVIL_KNIGHT,
            speech_style="pressure",
            current_day=1,
            existing_assignments={}
        )
        assert result["day_task"] == "frame"
        assert result["night_role"] == "saboteur"

    def test_speech_style_rational(self):
        """测试理性型分配悍跳"""
        result = assign_wolf_strategy(
            player_id=1,
            role_type=RoleType.WEREWOLF,
            speech_style="rational",
            current_day=1,
            existing_assignments={}
        )
        assert result["day_task"] == "bluff"
        assert result["night_role"] == "leader"

    def test_speech_style_agitation(self):
        """测试煽动型分配冲票"""
        result = assign_wolf_strategy(
            player_id=1,
            role_type=RoleType.WEREWOLF,
            speech_style="agitation",
            current_day=1,
            existing_assignments={}
        )
        assert result["day_task"] == "rush"
        assert result["night_role"] == "rusher"

    def test_speech_style_performance(self):
        """测试表演型分配倒钩"""
        result = assign_wolf_strategy(
            player_id=1,
            role_type=RoleType.WEREWOLF,
            speech_style="performance",
            current_day=1,
            existing_assignments={}
        )
        assert result["day_task"] == "hook"
        assert result["night_role"] == "supporter"

    def test_speech_style_pressure(self):
        """测试压力型分配互踩"""
        result = assign_wolf_strategy(
            player_id=1,
            role_type=RoleType.WEREWOLF,
            speech_style="pressure",
            current_day=1,
            existing_assignments={}
        )
        assert result["day_task"] == "frame"
        assert result["night_role"] == "saboteur"

    def test_speech_style_pua(self):
        """测试PUA型分配扰乱"""
        result = assign_wolf_strategy(
            player_id=1,
            role_type=RoleType.WEREWOLF,
            speech_style="pua",
            current_day=1,
            existing_assignments={}
        )
        assert result["day_task"] == "frame"

    def test_task_conflict_resolution(self):
        """测试任务冲突时自动降级"""
        # 第一个狼人分配了bluff
        existing = {1: "bluff"}
        result = assign_wolf_strategy(
            player_id=2,
            role_type=RoleType.WEREWOLF,
            speech_style="rational",  # 理性型默认bluff
            current_day=1,
            existing_assignments=existing
        )
        # 应该降级为其他任务
        assert result["day_task"] != "bluff"

    def test_day1_no_bluff_assigns_bluff(self):
        """测试第一天无bluff时自动分配"""
        result = assign_wolf_strategy(
            player_id=1,
            role_type=RoleType.WEREWOLF,
            speech_style=None,  # 无风格
            current_day=1,
            existing_assignments={}
        )
        assert result["day_task"] == "bluff"

    def test_default_assignment(self):
        """测试默认分工"""
        result = assign_wolf_strategy(
            player_id=1,
            role_type=None,
            speech_style=None,
            current_day=2,  # 非第一天
            existing_assignments={1: "bluff", 2: "hook", 3: "rush", 4: "frame"}
        )
        assert result["day_task"] == "silent"
        assert result["night_role"] == "supporter"


class TestGetDayTaskPrompt:
    """白天任务Prompt测试"""

    def test_bluff_prompt(self):
        """测试悍跳任务prompt"""
        prompt = get_day_task_prompt("bluff", {})
        assert "悍跳" in prompt
        assert "预言家" in prompt
        assert "策略要点" in prompt

    def test_hook_prompt(self):
        """测试倒钩任务prompt"""
        prompt = get_day_task_prompt("hook", {})
        assert "倒钩" in prompt
        assert "好人" in prompt
        assert "策略要点" in prompt

    def test_rush_prompt(self):
        """测试冲票任务prompt"""
        prompt = get_day_task_prompt("rush", {})
        assert "冲票" in prompt
        assert "投票" in prompt
        assert "策略要点" in prompt

    def test_frame_prompt(self):
        """测试互踩任务prompt"""
        prompt = get_day_task_prompt("frame", {})
        assert "做身份" in prompt or "搅乱" in prompt
        assert "策略要点" in prompt

    def test_silent_prompt(self):
        """测试潜水任务prompt"""
        prompt = get_day_task_prompt("silent", {})
        assert "潜水" in prompt or "低调" in prompt
        assert "策略要点" in prompt

    def test_unknown_task_fallback(self):
        """测试未知任务降级"""
        prompt = get_day_task_prompt("unknown", {})
        assert prompt  # 不应为空


class TestGetNightRolePrompt:
    """夜间角色Prompt测试"""

    def test_leader_prompt(self):
        """测试主导者prompt"""
        prompt = get_night_role_prompt("leader", {})
        assert "决策者" in prompt or "主导" in prompt

    def test_bluffer_prompt(self):
        """测试悍跳者prompt"""
        prompt = get_night_role_prompt("bluffer", {})
        assert "悍跳" in prompt

    def test_rusher_prompt(self):
        """测试冲锋手prompt"""
        prompt = get_night_role_prompt("rusher", {})
        assert "冲锋" in prompt

    def test_supporter_prompt(self):
        """测试配合者prompt"""
        prompt = get_night_role_prompt("supporter", {})
        assert "配合" in prompt or "支援" in prompt

    def test_saboteur_prompt(self):
        """测试搅局者prompt"""
        prompt = get_night_role_prompt("saboteur", {})
        assert "搅局" in prompt or "扰乱" in prompt

    def test_unknown_role_fallback(self):
        """测试未知角色降级"""
        prompt = get_night_role_prompt("unknown", {})
        assert prompt  # 不应为空


class TestSpeechStyleAssignments:
    """发言风格配置测试"""

    def test_all_styles_defined(self):
        """测试所有风格都有定义"""
        expected_styles = ["rational", "agitation", "performance", "pressure", "pua"]
        for style in expected_styles:
            assert style in SPEECH_STYLE_ASSIGNMENTS
            assert "day_task" in SPEECH_STYLE_ASSIGNMENTS[style]
            assert "night_role" in SPEECH_STYLE_ASSIGNMENTS[style]

    def test_unique_day_tasks(self):
        """测试不同风格分配不同任务（尽量避免冲突）"""
        tasks = [SPEECH_STYLE_ASSIGNMENTS[s]["day_task"] for s in SPEECH_STYLE_ASSIGNMENTS]
        # 至少应该有多种任务
        assert len(set(tasks)) >= 3


class TestRoleAssignments:
    """角色配置测试"""

    def test_all_wolf_roles_defined(self):
        """测试所有狼人角色都有定义"""
        wolf_roles = [RoleType.WEREWOLF, RoleType.WOLF_KING,
                      RoleType.WHITE_WOLF_KING, RoleType.WOLF_BEAUTY, RoleType.EVIL_KNIGHT]
        for role in wolf_roles:
            assert role in ROLE_ASSIGNMENTS
            assert "day_task" in ROLE_ASSIGNMENTS[role]
            assert "night_role" in ROLE_ASSIGNMENTS[role]

    def test_white_wolf_king_special(self):
        """测试白狼王特殊分工"""
        assignment = ROLE_ASSIGNMENTS[RoleType.WHITE_WOLF_KING]
        assert assignment["day_task"] == "bluff"
        assert assignment["night_role"] == "saboteur"

    def test_wolf_king_leader(self):
        """测试狼王适合做主导"""
        assignment = ROLE_ASSIGNMENTS[RoleType.WOLF_KING]
        assert assignment["night_role"] == "leader"

    def test_wolf_beauty_supporter(self):
        """测试狼美人适合做配合"""
        assignment = ROLE_ASSIGNMENTS[RoleType.WOLF_BEAUTY]
        assert assignment["night_role"] == "supporter"
