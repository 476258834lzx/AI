"""并发推理模块 - 支持多个PlayerAgent同时调用LLM"""
import asyncio
import time
from typing import Optional, Callable, Any
from dataclasses import dataclass, field
from concurrent.futures import ThreadPoolExecutor, as_completed
import logging

from .llm_pool import get_llm_pool, LLMResponse, LLMError, LLMTimeout, InferenceResult

logger = logging.getLogger(__name__)


@dataclass
class InferenceTask:
    """推理任务"""
    task_id: str
    player_id: int
    messages: list
    callback: Optional[Callable] = None
    timeout: float = 30.0
    priority: int = 0  # 优先级，数字越大优先级越高


class ConcurrentInference:
    """
    并发推理器 - 管理多个推理任务的并行执行

    功能:
    1. 批量提交推理任务
    2. 并发执行多个LLM调用
    3. 限流控制
    4. 任务优先级
    5. 结果回调
    """

    def __init__(
        self,
        max_concurrent: int = 5,
        batch_timeout: float = 120.0,
        use_async: bool = True,
    ):
        """
        Args:
            max_concurrent: 最大并发数
            batch_timeout: 批量任务超时时间
            use_async: 是否使用异步模式
        """
        self._max_concurrent = max_concurrent
        self._batch_timeout = batch_timeout
        self._use_async = use_async
        self._llm_pool = get_llm_pool()
        self._semaphore = asyncio.Semaphore(max_concurrent)
        self._executor = ThreadPoolExecutor(max_workers=max_concurrent)

        # 任务队列
        self._pending_tasks: list[InferenceTask] = []
        self._running_tasks: dict[str, asyncio.Task] = {}

    async def submit_async(
        self,
        player_id: int,
        messages: list,
        task_id: Optional[str] = None,
        callback: Optional[Callable] = None,
        timeout: float = 30.0,
        priority: int = 0,
    ) -> str:
        """
        提交异步推理任务

        Args:
            player_id: 玩家ID
            messages: 消息列表
            task_id: 任务ID（可选，自动生成）
            callback: 完成回调
            timeout: 超时时间
            priority: 优先级

        Returns:
            task_id: 任务ID
        """
        if task_id is None:
            task_id = f"task_{player_id}_{time.time()}"

        task = InferenceTask(
            task_id=task_id,
            player_id=player_id,
            messages=messages,
            callback=callback,
            timeout=timeout,
            priority=priority,
        )

        self._pending_tasks.append(task)
        # 按优先级排序
        self._pending_tasks.sort(key=lambda t: t.priority, reverse=True)

        # 创建异步任务
        async_task = asyncio.create_task(self._run_task(task))
        self._running_tasks[task_id] = async_task

        return task_id

    async def _run_task(self, task: InferenceTask) -> InferenceResult:
        """执行单个推理任务"""
        start_time = time.time()

        async with self._semaphore:
            try:
                response = await self._llm_pool.ainvoke(
                    messages=task.messages,
                    timeout=task.timeout,
                )

                result = InferenceResult(
                    task_id=task.task_id,
                    player_id=task.player_id,
                    success=True,
                    content=response.content,
                    latency=time.time() - start_time,
                )

                if task.callback:
                    task.callback(result)

                return result

            except (LLMError, LLMTimeout) as e:
                result = InferenceResult(
                    task_id=task.task_id,
                    player_id=task.player_id,
                    success=False,
                    error=str(e),
                    latency=time.time() - start_time,
                )

                if task.callback:
                    task.callback(result)

                return result

            finally:
                # 清理任务
                if task.task_id in self._running_tasks:
                    del self._running_tasks[task.task_id]

    async def batch_inference_async(
        self,
        requests: list[tuple[int, list]],
        timeout: Optional[float] = None,
    ) -> dict[int, InferenceResult]:
        """
        批量异步推理

        Args:
            requests: [(player_id, messages), ...]
            timeout: 超时时间

        Returns:
            {player_id: InferenceResult, ...}
        """
        timeout = timeout or self._batch_timeout
        results: dict[int, InferenceResult] = {}

        # 提交所有任务
        tasks = []
        for player_id, messages in requests:
            task_id = await self.submit_async(
                player_id=player_id,
                messages=messages,
                timeout=timeout,
            )
            tasks.append((task_id, player_id))

        # 等待所有任务完成
        try:
            done, pending = await asyncio.wait(
                [self._running_tasks[tid] for tid, _ in tasks],
                timeout=timeout,
                return_when=asyncio.ALL_COMPLETED,
            )

            # 收集结果
            for task in done:
                try:
                    result = task.result()
                    results[result.player_id] = result
                except Exception as e:
                    logger.error(f"获取任务结果失败: {e}")

            # 取消未完成的任务
            for task in pending:
                task.cancel()

        except Exception as e:
            logger.error(f"批量推理失败: {e}")

        return results

    def batch_inference_sync(
        self,
        requests: list[tuple[int, list]],
        timeout: Optional[float] = None,
    ) -> dict[int, InferenceResult]:
        """
        批量同步推理（使用线程池）

        Args:
            requests: [(player_id, messages), ...]
            timeout: 超时时间

        Returns:
            {player_id: InferenceResult, ...}
        """
        timeout = timeout or self._batch_timeout
        results: dict[int, InferenceResult] = {}
        futures = {}

        def run_sync(player_id: int, messages: list) -> InferenceResult:
            start_time = time.time()
            try:
                response = self._llm_pool.invoke(
                    messages=messages,
                    timeout=timeout,
                )
                return InferenceResult(
                    task_id=f"sync_{player_id}_{time.time()}",
                    player_id=player_id,
                    success=True,
                    content=response.content,
                    latency=time.time() - start_time,
                )
            except (LLMError, LLMTimeout) as e:
                return InferenceResult(
                    task_id=f"sync_{player_id}_{time.time()}",
                    player_id=player_id,
                    success=False,
                    error=str(e),
                    latency=time.time() - start_time,
                )

        # 提交所有任务到线程池
        for player_id, messages in requests:
            future = self._executor.submit(run_sync, player_id, messages)
            futures[future] = player_id

        # 等待完成
        for future in as_completed(futures, timeout=timeout):
            player_id = futures[future]
            try:
                results[player_id] = future.result()
            except Exception as e:
                logger.error(f"获取结果失败 player_id={player_id}: {e}")
                results[player_id] = InferenceResult(
                    task_id="",
                    player_id=player_id,
                    success=False,
                    error=str(e),
                )

        return results

    def batch_inference(
        self,
        requests: list[tuple[int, list]],
        timeout: Optional[float] = None,
    ) -> dict[int, InferenceResult]:
        """
        批量推理（自动选择同步/异步模式）

        Args:
            requests: [(player_id, messages), ...]
            timeout: 超时时间

        Returns:
            {player_id: InferenceResult, ...}
        """
        if self._use_async and asyncio.get_event_loop().is_running():
            # 如果在异步环境中，返回协程
            return asyncio.create_task(
                self.batch_inference_async(requests, timeout)
            )
        else:
            return self.batch_inference_sync(requests, timeout)

    async def parallel_speaks(
        self,
        player_speeches: list[tuple[int, str]],
        system_prompts: dict[int, str],
        game_contexts: dict[int, str],
    ) -> dict[int, str]:
        """
        并行发言 - 多个玩家同时发言

        Args:
            player_speeches: [(player_id, speech_prompt), ...]
            system_prompts: {player_id: system_prompt}
            game_contexts: {player_id: game_context}

        Returns:
            {player_id: speech_content, ...}
        """
        requests = []
        for player_id, speech_prompt in player_speeches:
            messages = [
                ("system", system_prompts.get(player_id, "")),
                ("human", game_contexts.get(player_id, "")),
                ("human", speech_prompt),
            ]
            requests.append((player_id, messages))

        results = await self.batch_inference_async(requests)

        speeches = {}
        for player_id, result in results.items():
            if result.success:
                speeches[player_id] = result.content
            else:
                speeches[player_id] = f"[推理失败: {result.error}]"

        return speeches

    async def parallel_votes(
        self,
        player_vote_info: dict[int, tuple[list[int], str]],
        system_prompts: dict[int, str],
        game_contexts: dict[int, str],
    ) -> dict[int, int]:
        """
        并行投票 - 多个玩家同时投票

        Args:
            player_vote_info: {player_id: (candidates, vote_prompt)}
            system_prompts: {player_id: system_prompt}
            game_contexts: {player_id: game_context}

        Returns:
            {player_id: target_id, ...}
        """
        requests = []
        for player_id, (candidates, vote_prompt) in player_vote_info.items():
            messages = [
                ("system", system_prompts.get(player_id, "")),
                ("human", game_contexts.get(player_id, "")),
                ("human", vote_prompt),
            ]
            requests.append((player_id, messages))

        results = await self.batch_inference_async(requests)

        votes = {}
        for player_id, result in results.items():
            if result.success:
                # 解析投票结果
                import re
                match = re.search(r'ID[：:]\s*(\d+)', result.content)
                if match:
                    votes[player_id] = int(match.group(1))
            else:
                votes[player_id] = -1  # 默认弃票

        return votes

    def get_pool_stats(self) -> dict:
        """获取LLM连接池统计"""
        return self._llm_pool.get_stats()

    def shutdown(self):
        """关闭推理器"""
        # 取消所有运行中的任务
        for task in self._running_tasks.values():
            task.cancel()

        # 关闭线程池
        self._executor.shutdown(wait=False)


# 全局并发推理器
_concurrent_inference: Optional[ConcurrentInference] = None


def get_concurrent_inference(**kwargs) -> ConcurrentInference:
    """获取并发推理器实例"""
    global _concurrent_inference
    if _concurrent_inference is None:
        _concurrent_inference = ConcurrentInference(**kwargs)
    return _concurrent_inference


def shutdown_concurrent_inference():
    """关闭并发推理器"""
    global _concurrent_inference
    if _concurrent_inference is not None:
        _concurrent_inference.shutdown()
        _concurrent_inference = None
