"""异步发言管理器 - 支持流式输出和狼人监听"""
import asyncio
import logging
from typing import Callable, Optional, Dict, List, Any, AsyncGenerator
from dataclasses import dataclass, field
from enum import Enum

from .event_system import EventBus, GameEvent, EventType

logger = logging.getLogger("game.async_speech")


class ThreatLevel(Enum):
    """威胁等级"""
    SAFE = "safe"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass
class SpeechState:
    """发言状态"""
    speaker_id: int
    is_active: bool = True
    full_text: str = ""
    chunks_count: int = 0
    start_time: float = 0.0
    interrupted: bool = False
    interrupt_reason: Optional[str] = None


@dataclass
class ExplodeCommand:
    """自爆指令"""
    wolf_id: int
    target_speaker_id: int
    threat_level: ThreatLevel
    reason: str
    timestamp: float = 0.0


class AsyncSpeechManager:
    """异步发言管理器 - 支持流式输出、狼人监听和发言中断"""

    def __init__(self, event_bus: Optional[EventBus] = None):
        self.event_bus = event_bus or EventBus()
        self._current_speech: Optional[SpeechState] = None
        self._wolf_listeners: Dict[int, Callable] = {}  # wolf_id -> threat_callback
        self._explode_queue: asyncio.Queue[ExplodeCommand] = asyncio.Queue()
        self._lock = asyncio.Lock()
        self._speech_tasks: List[asyncio.Task] = []

    async def start_speech(
        self,
        speaker_id: int,
        speech_generator: AsyncGenerator[str, None],
        callback: Optional[Callable[[str], None]] = None
    ) -> str:
        """
        启动异步发言，返回生成器

        Args:
            speaker_id: 发言者ID
            speech_generator: 发言内容生成器（异步）
            callback: 片段回调函数

        Returns:
            完整发言文本
        """
        import time

        async with self._lock:
            # 终止之前的发言
            if self._current_speech and self._current_speech.is_active:
                await self._interrupt_current_speech("新发言开始")

            self._current_speech = SpeechState(
                speaker_id=speaker_id,
                is_active=True,
                start_time=time.time()
            )

        full_text_parts = []

        try:
            async for chunk in speech_generator:
                async with self._lock:
                    if not self._current_speech or not self._current_speech.is_active:
                        # 发言已被中断
                        break

                    self._current_speech.full_text += chunk
                    self._current_speech.chunks_count += 1
                    full_text_parts.append(chunk)

                # 发布片段事件
                event = GameEvent(
                    event_type=EventType.SPEECH_CHUNK,
                    source_id=speaker_id,
                    data={"chunk": chunk, "full_text": self._current_speech.full_text}
                )
                self.event_bus.publish(event)

                # 调用回调
                if callback:
                    callback(chunk)

                # 检查狼人自爆指令
                explode_cmd = await self._check_explode()
                if explode_cmd:
                    await self._interrupt_speech(f"狼人自爆: {explode_cmd.reason}")
                    break

                # 短暂休眠以允许其他任务运行
                await asyncio.sleep(0.001)

        except asyncio.CancelledError:
            async with self._lock:
                if self._current_speech:
                    self._current_speech.interrupted = True
            logger.info(f"发言任务被取消: speaker={speaker_id}")

        finally:
            async with self._lock:
                if self._current_speech:
                    self._current_speech.is_active = False

            # 发布发言完成事件
            final_text = "".join(full_text_parts)
            event = GameEvent(
                event_type=EventType.SPEECH_COMPLETE,
                source_id=speaker_id,
                data={"full_text": final_text, "chunks_count": len(full_text_parts)}
            )
            self.event_bus.publish(event)

        return "".join(full_text_parts)

    def subscribe_wolf_listener(self, wolf_id: int, threat_callback: Callable[[str, str], None]):
        """
        订阅狼人监听器

        Args:
            wolf_id: 狼人ID
            threat_callback: 威胁回调函数 (threat_level: str, reason: str) -> None
        """
        self._wolf_listeners[wolf_id] = threat_callback
        logger.info(f"狼人监听器已订阅: wolf_id={wolf_id}")

    def unsubscribe_wolf_listener(self, wolf_id: int):
        """取消订阅狼人监听器"""
        if wolf_id in self._wolf_listeners:
            del self._wolf_listeners[wolf_id]
            logger.info(f"狼人监听器已取消订阅: wolf_id={wolf_id}")

    async def _check_explode(self) -> Optional[ExplodeCommand]:
        """检查是否有待处理的狼人自爆指令"""
        try:
            # 非阻塞检查
            cmd = self._explode_queue.get_nowait()
            return cmd
        except asyncio.QueueEmpty:
            return None

    def push_explode_command(self, cmd: ExplodeCommand):
        """推送自爆指令到队列（供外部调用）"""
        self._explode_queue.put_nowait(cmd)

    async def check_interrupt(self) -> Optional[Dict[str, Any]]:
        """
        检查是否有自爆指令

        Returns:
            自爆指令信息，如果无则返回None
        """
        try:
            cmd = self._explode_queue.get_nowait()
            return {
                "wolf_id": cmd.wolf_id,
                "target_speaker_id": cmd.target_speaker_id,
                "threat_level": cmd.threat_level.value,
                "reason": cmd.reason
            }
        except asyncio.QueueEmpty:
            return None

    async def _interrupt_current_speech(self, reason: str):
        """中断当前发言"""
        if self._current_speech:
            self._current_speech.interrupted = True
            self._current_speech.interrupt_reason = reason
            self._current_speech.is_active = False

            # 发布中断事件
            event = GameEvent(
                event_type=EventType.SPEECH_INTERRUPT,
                source_id=self._current_speech.speaker_id,
                data={"reason": reason}
            )
            self.event_bus.publish(event)

    async def interrupt_speech(self, reason: str):
        """
        中断发言

        Args:
            reason: 中断原因
        """
        async with self._lock:
            await self._interrupt_current_speech(reason)
        logger.info(f"发言已中断: reason={reason}")

    def get_current_speech_state(self) -> Optional[SpeechState]:
        """获取当前发言状态"""
        return self._current_speech

    def get_latest_explode_command(self) -> Optional[ExplodeCommand]:
        """
        获取最新的自爆指令（非异步版本，供同步调用使用）

        Returns:
            最新自爆指令，如果队列为空则返回None
        """
        try:
            return self._explode_queue.get_nowait()
        except asyncio.QueueEmpty:
            return None

    async def wait_for_speech_chunk(
        self,
        speech_generator: AsyncGenerator[str, None],
        timeout: Optional[float] = None
    ) -> AsyncGenerator[str, None]:
        """
        包装生成器以支持超时

        Args:
            speech_generator: 发言生成器
            timeout: 超时时间（秒）

        Yields:
            发言片段
        """
        try:
            async for chunk in asyncio.wait_for(speech_generator.__anext__(), timeout=timeout):
                yield chunk
        except asyncio.TimeoutError:
            logger.warning("发言片段获取超时")
        except StopAsyncIteration:
            pass


# 全局异步发言管理器实例
_async_speech_manager: Optional[AsyncSpeechManager] = None


def get_async_speech_manager() -> AsyncSpeechManager:
    """获取全局异步发言管理器（单例）"""
    global _async_speech_manager
    if _async_speech_manager is None:
        _async_speech_manager = AsyncSpeechManager()
    return _async_speech_manager
