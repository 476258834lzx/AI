"""游戏专用日志记录器"""
import logging
from typing import Optional, Dict, Any
from datetime import datetime
from enum import Enum


class GameEventLevel(Enum):
    """游戏事件级别"""
    CRITICAL = "CRITICAL"    # 游戏结束、胜负判定
    IMPORTANT = "IMPORTANT"  # 重要事件（玩家死亡、技能使用）
    NORMAL = "NORMAL"       # 普通事件（发言、投票）
    DEBUG = "DEBUG"         # 调试信息


class GameLogger:
    """游戏日志记录器"""

    def __init__(self, name: str = "game"):
        self.logger = logging.getLogger(name)
        self.event_logger = logging.getLogger("game.events")
        self.llm_logger = logging.getLogger("game.llm")

    # ===== 游戏事件日志 =====

    def game_start(self, player_count: int, mode: str):
        """游戏开始"""
        self.logger.info(f"游戏开始 | 玩家数: {player_count} | 模式: {mode}")

    def game_end(self, winner: str, reason: str = ""):
        """游戏结束"""
        self.logger.info(f"游戏结束 | 获胜方: {winner} | 原因: {reason}")

    def player_death(self, player_id: int, player_name: str, cause: str, role: str = ""):
        """玩家死亡"""
        msg = f"玩家死亡 | {player_name}(ID:{player_id})"
        if role:
            msg += f" | 角色: {role}"
        msg += f" | 原因: {cause}"
        self.event_logger.info(msg)
        self.logger.info(msg)

    def player_revive(self, player_id: int, player_name: str, cause: str):
        """玩家复活"""
        msg = f"玩家复活 | {player_name}(ID:{player_id}) | 原因: {cause}"
        self.event_logger.info(msg)
        self.logger.info(msg)

    def phase_change(self, from_phase: str, to_phase: str, day: int = 1):
        """阶段转换"""
        msg = f"阶段转换 | 第{day}天 | {from_phase} -> {to_phase}"
        self.event_logger.info(msg)
        self.logger.info(msg)

    def skill_used(self, player_id: int, player_name: str, skill: str, target_id: int = -1):
        """技能使用"""
        msg = f"技能使用 | {player_name}(ID:{player_id}) 使用 {skill}"
        if target_id >= 0:
            msg += f" | 目标: ID:{target_id}"
        self.event_logger.info(msg)
        self.logger.info(msg)

    def sheriff_elected(self, player_id: int, player_name: str):
        """警长当选"""
        msg = f"警长当选 | {player_name}(ID:{player_id})"
        self.event_logger.info(msg)
        self.logger.info(msg)

    def love_linked(self, lover1_id: int, lover1_name: str,
                   lover2_id: int, lover2_name: str, love_type: str):
        """情侣连线"""
        msg = f"情侣连线 | {lover1_name}(ID:{lover1_id}) - {lover2_name}(ID:{lover2_id}) | 类型: {love_type}"
        self.event_logger.info(msg)
        self.logger.info(msg)

    def hunter_shoot(self, player_id: int, player_name: str, target_id: int, target_name: str):
        """猎人开枪"""
        msg = f"猎人开枪 | {player_name}(ID:{player_id}) 带走 {target_name}(ID:{target_id})"
        self.event_logger.info(msg)
        self.logger.info(msg)

    def wild_child_convert(self, player_id: int, player_name: str, idol_id: int, idol_name: str):
        """野孩子转换"""
        msg = f"野孩子转换 | {player_name}(ID:{player_id}) 偶像 {idol_name}(ID:{idol_id}) 死亡，转换为狼人"
        self.event_logger.info(msg)
        self.logger.info(msg)

    def evil_knight_retaliate(self, player_id: int, player_name: str,
                              attacker_id: int, attacker_name: str, cause: str):
        """恶灵骑士反伤"""
        msg = f"恶灵骑士反伤 | {player_name}(ID:{player_id}) 反伤 {attacker_name}(ID:{attacker_id}) | 原因: {cause}"
        self.event_logger.info(msg)
        self.logger.warning(msg)

    # ===== 投票日志 =====

    def vote_start(self, candidates: list):
        """投票开始"""
        self.logger.info(f"投票开始 | 候选人: {candidates}")

    def vote_cast(self, voter_id: int, voter_name: str, target_id: int, target_name: str):
        """投票"""
        self.logger.debug(f"投票 | {voter_name}(ID:{voter_id}) 投给 {target_name}(ID:{target_id})")

    def vote_result(self, eliminated_id: int, eliminated_name: str,
                   vote_counts: Dict[int, int], is_tie: bool = False):
        """投票结果"""
        if is_tie:
            msg = f"投票结果 | 平票 | 无人出局"
        else:
            msg = f"投票结果 | {eliminated_name}(ID:{eliminated_id}) 出局"
        msg += f" | 票数: {vote_counts}"
        self.event_logger.info(msg)
        self.logger.info(msg)

    # ===== 发言日志 =====

    def speech_start(self, speaker_id: int, speaker_name: str, round_num: int):
        """发言开始"""
        self.logger.debug(f"发言开始 | {speaker_name}(ID:{speaker_id}) | 第{round_num}轮")

    def speech_end(self, speaker_id: int, speaker_name: str, content_preview: str):
        """发言结束"""
        preview = content_preview[:50] + "..." if len(content_preview) > 50 else content_preview
        self.logger.debug(f"发言结束 | {speaker_name}(ID:{speaker_id}) | 内容: {preview}")

    # ===== LLM调用日志 =====

    def llm_call_start(self, player_id: int, player_name: str, action: str):
        """LLM调用开始"""
        msg = f"LLM调用开始 | {player_name}(ID:{player_id}) | 动作: {action}"
        self.llm_logger.debug(msg)

    def llm_call_end(self, player_id: int, player_name: str, action: str,
                    duration: float, success: bool = True):
        """LLM调用结束"""
        status = "成功" if success else "失败"
        msg = f"LLM调用结束 | {player_name}(ID:{player_id}) | 动作: {action} | 耗时: {duration:.2f}s | {status}"
        if success:
            self.llm_logger.debug(msg)
        else:
            self.llm_logger.warning(msg)

    def llm_call_error(self, player_id: int, player_name: str, action: str, error: str):
        """LLM调用错误"""
        msg = f"LLM调用错误 | {player_name}(ID:{player_id}) | 动作: {action} | 错误: {error}"
        self.llm_logger.error(msg)
        self.logger.error(msg)

    def llm_retry(self, player_id: int, player_name: str, action: str,
                 attempt: int, max_retries: int):
        """LLM重试"""
        msg = f"LLM重试 | {player_name}(ID:{player_id}) | 动作: {action} | 重试: {attempt}/{max_retries}"
        self.llm_logger.warning(msg)

    # ===== 调试日志 =====

    def debug_state(self, state: Dict[str, Any]):
        """状态调试"""
        self.logger.debug(f"状态更新 | {state}")

    def debug_wolf_kill_target(self, target_id: int, target_name: str):
        """狼人刀人目标"""
        self.logger.debug(f"狼人刀人 | 目标: {target_name}(ID:{target_id})")

    def debug_guardian_protect(self, guardian_id: int, target_id: int, target_name: str):
        """守卫守护目标"""
        self.logger.debug(f"守卫守护 | 守卫(ID:{guardian_id}) 守护 {target_name}(ID:{target_id})")


# 全局游戏日志器
game_logger = GameLogger("game")


def get_game_logger() -> GameLogger:
    """获取游戏日志器"""
    return game_logger
