"""狼人监听器 - 监听发言流并评估威胁、决定自爆"""
import asyncio
import logging
import re
from typing import Optional, Callable, Dict, Any, List
from dataclasses import dataclass
from enum import Enum

from .async_speech import AsyncSpeechManager, ThreatLevel, ExplodeCommand, get_async_speech_manager
from .event_system import EventBus, GameEvent, EventType
from .wolf_prompts import (
    WolfThreatAssessmentPrompt,
    WolfExplodeDecisionPrompt,
    WolfLastWordsPrompt,
    get_threat_assessment_prompt,
    get_explode_decision_prompt,
    get_last_words_prompt,
)

logger = logging.getLogger("game.wolf_listener")


@dataclass
class ThreatAssessment:
    """威胁评估结果"""
    threat_level: ThreatLevel
    reason: str
    keywords: List[str]
    confidence: float  # 置信度 0.0 - 1.0


class WolfListener:
    """
    狼人监听器 - 实时监听发言流，评估威胁等级，决定是否自爆

    功能：
    1. 实时接收发言片段
    2. 基于关键词和语义分析评估威胁
    3. 累积威胁评分后决定是否自爆
    4. 支持多狼人并行监听
    """

    # 威胁关键词配置
    THREAT_KEYWORDS = {
        ThreatLevel.CRITICAL: [
            "查杀", "狼人", "悍跳", "自爆", "我就是狼",
            "我是狼", "金水", "银水", "泼死", "毒死"
        ],
        ThreatLevel.HIGH: [
            "质疑", "怀疑", "不像好人", "发言奇怪", "爆狼",
            "踩", "保", "对立", "对立面", "狼坑"
        ],
        ThreatLevel.MEDIUM: [
            "分析", "认为", "感觉", "可能是", "待定",
            "观察", "看法", "想法", "发言"
        ],
        ThreatLevel.LOW: [
            "过", "跳过", "同意", "没意见", "赞"
        ]
    }

    # 自爆触发阈值（累积分数）
    EXPLODE_THRESHOLD = 8.0
    CRITICAL_WEIGHT = 3.0
    HIGH_WEIGHT = 2.0
    MEDIUM_WEIGHT = 1.0
    LOW_WEIGHT = 0.3

    def __init__(
        self,
        wolf_id: int,
        async_speech_manager: Optional[AsyncSpeechManager] = None,
        event_bus: Optional[EventBus] = None
    ):
        self.wolf_id = wolf_id
        self.async_speech_manager = async_speech_manager or get_async_speech_manager()
        self.event_bus = event_bus or EventBus()

        # 威胁累积分数
        self._threat_score: float = 0.0
        self._current_target_id: Optional[int] = None
        self._is_listening: bool = False
        self._accumulated_text: str = ""
        self._last_assessment: Optional[ThreatAssessment] = None

        # 监听任务
        self._listen_task: Optional[asyncio.Task] = None

        # 自动订阅到发言管理器
        self.async_speech_manager.subscribe_wolf_listener(
            self.wolf_id,
            self._on_threat_detected
        )

    async def start_listening(self, target_speaker_id: int) -> asyncio.Task:
        """
        开始监听发言流（异步版本）

        Args:
            target_speaker_id: 目标发言者ID

        Returns:
            监听任务
        """
        self._current_target_id = target_speaker_id
        self._is_listening = True
        self._threat_score = 0.0
        self._accumulated_text = ""

        # 创建监听任务
        self._listen_task = asyncio.create_task(self._listen_loop())

        # 订阅发言事件
        self.event_bus.subscribe(EventType.SPEECH_CHUNK, self._on_speech_chunk)
        self.event_bus.subscribe(EventType.SPEECH_COMPLETE, self._on_speech_complete)

        logger.info(f"狼人监听器启动: wolf={self.wolf_id}, target={target_speaker_id}")
        return self._listen_task

    def start_listening_sync(self, target_speaker_id: int) -> None:
        """
        开始监听发言流（同步版本，供graph.py同步调用使用）

        Args:
            target_speaker_id: 目标发言者ID
        """
        self._current_target_id = target_speaker_id
        self._is_listening = True
        self._threat_score = 0.0
        self._accumulated_text = ""

        # 获取或创建事件循环来创建异步任务
        try:
            loop = asyncio.get_running_loop()
            # 运行中的循环，直接创建任务
            self._listen_task = loop.create_task(self._listen_loop())
        except RuntimeError:
            # 没有运行中的循环，创建一个新的并在后台运行
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            self._listen_task = loop.create_task(self._listen_loop())
            # 在后台线程运行事件循环
            import threading
            thread = threading.Thread(target=loop.run_forever, daemon=True)
            thread.start()

        # 订阅发言事件
        self.event_bus.subscribe(EventType.SPEECH_CHUNK, self._on_speech_chunk)
        self.event_bus.subscribe(EventType.SPEECH_COMPLETE, self._on_speech_complete)

        logger.info(f"狼人监听器启动(同步): wolf={self.wolf_id}, target={target_speaker_id}")

    async def stop_listening(self):
        """停止监听"""
        self._is_listening = False

        if self._listen_task:
            self._listen_task.cancel()
            try:
                await self._listen_task
            except asyncio.CancelledError:
                pass
            self._listen_task = None

        # 取消订阅
        self.event_bus.unsubscribe(EventType.SPEECH_CHUNK, self._on_speech_chunk)
        self.event_bus.unsubscribe(EventType.SPEECH_COMPLETE, self._on_speech_complete)

        # 取消订阅发言管理器
        self.async_speech_manager.unsubscribe_wolf_listener(self.wolf_id)

        logger.info(f"狼人监听器停止: wolf={self.wolf_id}")

    async def _listen_loop(self):
        """监听循环 - 持续评估威胁"""
        while self._is_listening:
            # 检查是否达到自爆阈值
            if self._threat_score >= self.EXPLODE_THRESHOLD:
                await self._trigger_explode()
                break

            # 短暂休眠后继续评估
            await asyncio.sleep(0.1)

    def _on_speech_chunk(self, event: GameEvent):
        """处理发言片段事件"""
        if event.source_id != self._current_target_id:
            return

        chunk = event.data.get("chunk", "")
        self._accumulated_text += chunk

        # 评估当前片段威胁
        assessment = self.assess_threat(chunk)
        if assessment:
            self._update_threat_score(assessment)

    def _on_speech_complete(self, event: GameEvent):
        """处理发言完成事件"""
        if event.source_id != self._current_target_id:
            return

        # 发言完成时检查是否需要自爆
        if self._threat_score >= self.EXPLODE_THRESHOLD:
            try:
                loop = asyncio.get_running_loop()
                loop.create_task(self._trigger_explode())
            except RuntimeError:
                # 没有运行中的循环，暂不处理
                pass

    def assess_threat(self, speech_chunk: str) -> Optional[ThreatAssessment]:
        """
        评估发言片段的威胁等级

        Args:
            speech_chunk: 发言片段文本

        Returns:
            威胁评估结果
        """
        if not speech_chunk:
            return None

        found_keywords: Dict[ThreatLevel, List[str]] = {
            ThreatLevel.CRITICAL: [],
            ThreatLevel.HIGH: [],
            ThreatLevel.MEDIUM: [],
            ThreatLevel.LOW: []
        }

        # 关键词匹配
        for level, keywords in self.THREAT_KEYWORDS.items():
            for keyword in keywords:
                if keyword in speech_chunk:
                    found_keywords[level].append(keyword)

        # 计算威胁等级
        if found_keywords[ThreatLevel.CRITICAL]:
            level = ThreatLevel.CRITICAL
            confidence = min(1.0, len(found_keywords[ThreatLevel.CRITICAL]) * 0.3 + 0.5)
        elif found_keywords[ThreatLevel.HIGH]:
            level = ThreatLevel.HIGH
            confidence = min(1.0, len(found_keywords[ThreatLevel.HIGH]) * 0.25 + 0.4)
        elif found_keywords[ThreatLevel.MEDIUM]:
            level = ThreatLevel.MEDIUM
            confidence = min(1.0, len(found_keywords[ThreatLevel.MEDIUM]) * 0.2 + 0.3)
        elif found_keywords[ThreatLevel.LOW]:
            level = ThreatLevel.LOW
            confidence = 0.2
        else:
            # 无关键词但有文本，低威胁
            level = ThreatLevel.SAFE
            confidence = 0.1

        all_keywords = (
            found_keywords[ThreatLevel.CRITICAL] +
            found_keywords[ThreatLevel.HIGH] +
            found_keywords[ThreatLevel.MEDIUM]
        )

        reason = f"检测到关键词: {', '.join(all_keywords)}" if all_keywords else "发言文本分析"

        self._last_assessment = ThreatAssessment(
            threat_level=level,
            reason=reason,
            keywords=all_keywords,
            confidence=confidence
        )

        # 发布威胁评估事件
        event = GameEvent(
            event_type=EventType.WOLF_THREAT_ASSESSMENT,
            source_id=self.wolf_id,
            target_id=self._current_target_id or -1,
            data={
                "threat_level": level.value,
                "threat_score": self._threat_score,
                "reason": reason,
                "confidence": confidence
            }
        )
        self.event_bus.publish(event)

        return self._last_assessment

    def _update_threat_score(self, assessment: ThreatAssessment):
        """更新威胁累积分数"""
        if assessment.threat_level == ThreatLevel.SAFE:
            # 安全发言，分数略微下降
            self._threat_score = max(0.0, self._threat_score - 0.1)
        else:
            # 根据等级和置信度增加分数
            level_weights = {
                ThreatLevel.CRITICAL: self.CRITICAL_WEIGHT,
                ThreatLevel.HIGH: self.HIGH_WEIGHT,
                ThreatLevel.MEDIUM: self.MEDIUM_WEIGHT,
                ThreatLevel.LOW: self.LOW_WEIGHT
            }
            weight = level_weights.get(assessment.threat_level, 0.0)
            self._threat_score += weight * assessment.confidence

        logger.debug(
            f"威胁分数更新: wolf={self.wolf_id}, "
            f"level={assessment.threat_level.value}, "
            f"score={self._threat_score:.2f}"
        )

    def decide_explode(self, threat_level: Optional[str] = None) -> bool:
        """
        决定是否自爆

        Args:
            threat_level: 可选的威胁等级覆盖

        Returns:
            True表示决定自爆，False表示不自爆
        """
        # 显式指定高威胁等级时强制自爆
        if threat_level in [ThreatLevel.CRITICAL.value, ThreatLevel.HIGH.value]:
            return True

        # 累积分数达到阈值时自爆
        if self._threat_score >= self.EXPLODE_THRESHOLD:
            return True

        # 置信度高的关键威胁时自爆
        if self._last_assessment:
            if (self._last_assessment.threat_level == ThreatLevel.CRITICAL and
                self._last_assessment.confidence >= 0.8):
                return True

        return False

    async def _trigger_explode(self):
        """触发自爆"""
        level = self._last_assessment.threat_level if self._last_assessment else ThreatLevel.MEDIUM

        explode_cmd = ExplodeCommand(
            wolf_id=self.wolf_id,
            target_speaker_id=self._current_target_id or -1,
            threat_level=level,
            reason=self._last_assessment.reason if self._last_assessment else "威胁累积超限"
        )

        # 推送自爆指令到发言管理器
        self.async_speech_manager.push_explode_command(explode_cmd)

        # 发布自爆事件
        event = GameEvent(
            event_type=EventType.EXPLODE_COMMAND,
            source_id=self.wolf_id,
            target_id=self._current_target_id or -1,
            data={
                "threat_level": level.value,
                "reason": explode_cmd.reason,
                "threat_score": self._threat_score
            }
        )
        self.event_bus.publish(event)

        logger.warning(
            f"狼人自爆触发: wolf={self.wolf_id}, "
            f"target={self._current_target_id}, "
            f"level={level.value}, score={self._threat_score:.2f}"
        )

        # 停止监听
        await self.stop_listening()

    def _on_threat_detected(self, threat_level: str, reason: str):
        """威胁检测回调（供外部调用）"""
        logger.info(f"狼人{self.wolf_id}检测到{threat_level}威胁: {reason}")

    def get_threat_score(self) -> float:
        """获取当前威胁分数"""
        return self._threat_score

    def get_accumulated_text(self) -> str:
        """获取累积的发言文本"""
        return self._accumulated_text

    def reset_threat_score(self):
        """重置威胁分数"""
        self._threat_score = 0.0
        self._accumulated_text = ""
        self._last_assessment = None
        logger.info(f"威胁分数已重置: wolf={self.wolf_id}")

    def get_threat_assessment_with_llm(
        self,
        speaker_id: int,
        speaker_name: str,
        claimed_role: str,
        current_day: int,
        alive_players: list,
        alive_wolves: list,
        sheriff_info: str = "无"
    ) -> str:
        """
        使用LLM进行威胁评估（基于wolf_prompts）

        Args:
            speaker_id: 发言者ID
            speaker_name: 发言者名称
            claimed_role: 发言者声称的角色
            current_day: 当前天数
            alive_players: 存活玩家列表
            alive_wolves: 存活狼人列表
            sheriff_info: 警长信息

        Returns:
            LLM生成的威胁评估结果
        """
        prompt = get_threat_assessment_prompt(
            speaker_id=speaker_id,
            speaker_name=speaker_name,
            claimed_role=claimed_role,
            speech_content=self._accumulated_text or "（发言进行中）",
            current_day=current_day,
            alive_players=[str(p) for p in alive_players],
            alive_wolves=[str(w) for w in alive_wolves],
            sheriff_info=sheriff_info,
            dead_players="无",
            previous_speakers="无",
            speaker_stance="未知"
        )
        return prompt

    def get_explode_decision_with_llm(
        self,
        threat_level: str,
        threat_reasons: list,
        wolf_role: str,
        suggestion: bool = True,
        explode_benefits: str = "保护队友",
        explode_risks: str = "损失狼人",
        my_skill: str = "无",
        my_trait: str = "谨慎",
        current_day: int = 1,
        alive_count: int = 8,
        wolf_count: int = 3,
        good_count: int = 5,
        wolf_advantage: str = "均衡",
        alive_wolves: list = None,
        wolf_team_status: str = "正常",
        possible_targets: list = None
    ) -> str:
        """
        使用LLM进行自爆决策（基于wolf_prompts）

        Args:
            threat_level: 威胁等级
            threat_reasons: 威胁原因列表
            wolf_role: 狼人角色
            suggestion: 是否建议自爆
            explode_benefits: 自爆收益
            explode_risks: 自爆风险
            my_skill: 角色技能
            my_trait: 角色特性
            current_day: 当前天数
            alive_count: 存活玩家数
            wolf_count: 狼人数
            good_count: 好人数
            wolf_advantage: 狼人优势
            alive_wolves: 存活狼人列表
            wolf_team_status: 狼队状态
            possible_targets: 可选的自爆目标列表

        Returns:
            LLM生成的自爆决策
        """
        prompt = get_explode_decision_prompt(
            threat_level=threat_level,
            threat_reasons=threat_reasons,
            suggestion=suggestion,
            explode_benefits=explode_benefits,
            explode_risks=explode_risks,
            my_role=wolf_role,
            my_skill=my_skill,
            my_trait=my_trait,
            current_day=current_day,
            alive_count=alive_count,
            wolf_count=wolf_count,
            good_count=good_count,
            wolf_advantage=wolf_advantage,
            alive_wolves=alive_wolves or [],
            wolf_team_status=wolf_team_status,
            possible_targets=possible_targets
        )
        return prompt


class WolfListenerPool:
    """狼人监听器池 - 管理多个狼人的监听器"""

    def __init__(self, async_speech_manager: Optional[AsyncSpeechManager] = None):
        self.async_speech_manager = async_speech_manager or get_async_speech_manager()
        self._listeners: Dict[int, WolfListener] = {}

    def create_listener(self, wolf_id: int) -> WolfListener:
        """创建狼人监听器"""
        if wolf_id in self._listeners:
            return self._listeners[wolf_id]

        listener = WolfListener(
            wolf_id=wolf_id,
            async_speech_manager=self.async_speech_manager
        )
        self._listeners[wolf_id] = listener
        return listener

    def get_listener(self, wolf_id: int) -> Optional[WolfListener]:
        """获取狼人监听器"""
        return self._listeners.get(wolf_id)

    async def start_listening_for_all(
        self,
        wolf_ids: List[int],
        target_speaker_id: int
    ):
        """为所有狼人启动监听"""
        tasks = []
        for wolf_id in wolf_ids:
            listener = self.create_listener(wolf_id)
            task = await listener.start_listening(target_speaker_id)
            tasks.append(task)

        return tasks

    async def stop_all_listeners(self):
        """停止所有狼人监听"""
        for listener in self._listeners.values():
            await listener.stop_listening()
        self._listeners.clear()


# 全局狼人监听器池
_wolf_listener_pool: Optional[WolfListenerPool] = None


def get_wolf_listener_pool() -> WolfListenerPool:
    """获取全局狼人监听器池"""
    global _wolf_listener_pool
    if _wolf_listener_pool is None:
        _wolf_listener_pool = WolfListenerPool()
    return _wolf_listener_pool
