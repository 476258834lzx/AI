"""LLM连接池和复用模块"""
import time
import threading
import asyncio
from typing import Optional, Dict, Any, List, Callable, Iterator
from dataclasses import dataclass, field
from queue import Queue, Empty
from enum import Enum
import logging
from concurrent.futures import ThreadPoolExecutor, Future

from .config import LLMProvider

logger = logging.getLogger("game.llm")

try:
    from langchain_ollama import ChatOllama
    from langchain_openai import ChatOpenAI
    HAS_LANGCHAIN = True
except ImportError:
    HAS_LANGCHAIN = False


@dataclass
class LLMConfig:
    """LLM配置"""
    provider: LLMProvider = LLMProvider.OLLAMA
    model: str = "qwen3.5"
    base_url: str = "http://localhost:11434"
    api_key: str = "EMPTY"
    temperature: float = 0.7
    timeout: int = 120
    max_retries: int = 3
    retry_delay: float = 2.0
    max_model_len: int = 102400  # 最大上下文长度


@dataclass
class LLMRequest:
    """LLM请求"""
    request_id: str
    messages: List[Dict]
    player_id: int
    action_type: str
    callback: Optional[Callable] = None
    priority: int = 0
    timestamp: float = field(default_factory=time.time)


@dataclass
class LLMResponse:
    """LLM响应"""
    request_id: str
    success: bool
    content: Any = None
    error: Optional[str] = None
    duration: float = 0.0


class LLMConnection:
    """LLM连接"""

    def __init__(self, client: Any, provider: LLMProvider):
        self.client = client
        self.provider = provider
        self.is_busy = False
        self.is_alive = True
        self.total_calls = 0
        self.failed_calls = 0
        self.last_used = 0.0
        self.lock = threading.Lock()

    def mark_busy(self):
        with self.lock:
            self.is_busy = True
            self.last_used = time.time()

    def mark_free(self):
        with self.lock:
            self.is_busy = False

    def record_success(self):
        with self.lock:
            self.total_calls += 1

    def record_failure(self):
        with self.lock:
            self.total_calls += 1
            self.failed_calls += 1

    def get_success_rate(self) -> float:
        if self.total_calls == 0:
            return 1.0
        return (self.total_calls - self.failed_calls) / self.total_calls


class LLMPool:
    """LLM连接池 - 兼容player_agent的接口"""

    def __init__(self, pool_size: int = 3, max_concurrent_per_client: int = 5, config: Optional[LLMConfig] = None):
        self.pool_size = pool_size
        self.max_concurrent = max_concurrent_per_client
        self.config = config or self._get_default_config()
        self.connections: List[LLMConnection] = []
        self.available_connections: Queue = Queue()
        self.semaphore = threading.Semaphore(max_concurrent_per_client)
        # 修复: 添加异步信号量实现真正的并行
        self._async_semaphore: Optional[asyncio.Semaphore] = None
        self._init_pool()

    def _ensure_async_semaphore(self):
        """确保异步信号量已初始化"""
        if self._async_semaphore is None:
            self._async_semaphore = asyncio.Semaphore(self.max_concurrent)

    def _get_default_config(self) -> LLMConfig:
        """获取默认配置"""
        import os
        provider = os.getenv("LLM_PROVIDER", "ollama")
        return LLMConfig(
            provider=LLMProvider(provider),
            model=os.getenv("LLM_MODEL", "qwen3.5"),
            base_url=os.getenv("LLM_BASE_URL", "http://localhost:11434"),
            api_key=os.getenv("LLM_API_KEY", "EMPTY"),
            temperature=0.7,
            timeout=30,
        )

    def _init_pool(self):
        """初始化连接池"""
        if not HAS_LANGCHAIN:
            logger.warning("LangChain未安装，无法初始化LLM连接池")
            return

        for i in range(self.pool_size):
            try:
                client = self._create_client(self.config)
                conn = LLMConnection(client, self.config.provider)
                self.connections.append(conn)
                self.available_connections.put(conn)
                logger.info(f"LLM连接池: 创建连接 {i + 1}/{self.pool_size}")
            except Exception as e:
                logger.error(f"LLM连接池: 创建连接失败 {i + 1}: {e}")

        if not self.connections:
            logger.error("LLM连接池: 所有连接创建失败")

    def _create_client(self, config: LLMConfig) -> Any:
        """创建LLM客户端"""
        if config.provider in [LLMProvider.VLLM, LLMProvider.SGLANG, LLMProvider.OPENAI]:
            return ChatOpenAI(
                model=config.model,
                base_url=config.base_url,
                api_key=config.api_key,
                temperature=config.temperature,
                timeout=config.timeout,
                max_tokens=8192,  # 输出最大tokens
            )
        else:
            return ChatOllama(
                model=config.model,
                base_url=config.base_url,
                temperature=config.temperature,
                timeout=config.timeout,
                keep_alive="5m",
            )

    def get_connection(self, timeout: float = 30.0) -> Optional[LLMConnection]:
        """获取可用连接"""
        try:
            conn = self.available_connections.get(timeout=timeout)
            if not conn.is_alive:
                conn = self._recreate_connection(conn)
            return conn
        except Empty:
            logger.warning("LLM连接池: 获取连接超时")
            return None

    def return_connection(self, conn: LLMConnection):
        """归还连接"""
        if conn.is_alive:
            self.available_connections.put(conn)
        else:
            self._recreate_connection(conn)

    def _recreate_connection(self, old_conn: LLMConnection) -> LLMConnection:
        """重新创建连接"""
        try:
            client = self._create_client(self.config)
            new_conn = LLMConnection(client, self.config.provider)
            if old_conn in self.connections:
                idx = self.connections.index(old_conn)
                self.connections[idx] = new_conn
            self.available_connections.put(new_conn)
            logger.info("LLM连接池: 重新创建连接")
            return new_conn
        except Exception as e:
            logger.error(f"LLM连接池: 重新创建连接失败: {e}")
            return old_conn

    def close_all(self):
        """关闭所有连接"""
        for conn in self.connections:
            conn.is_alive = False
        self.connections.clear()

    def get_stats(self) -> Dict[str, Any]:
        """获取连接池统计"""
        return {
            "total_connections": len(self.connections),
            "available": self.available_connections.qsize(),
            "in_use": len(self.connections) - self.available_connections.qsize(),
        }

    async def batch_inference(self, requests: List[tuple]) -> Dict[int, LLMResponse]:
        """批量推理 - 真正的并行调用"""
        self._ensure_async_semaphore()

        async def bounded_invoke(player_id: int, messages: List[Dict]) -> tuple:
            async with self._async_semaphore:  # 使用异步信号量控制并发
                result = await self._async_invoke(player_id, messages)
                return player_id, result

        tasks = [bounded_invoke(pid, msgs) for pid, msgs in requests]
        completed = await asyncio.gather(*tasks, return_exceptions=True)

        results = {}
        for item in completed:
            if isinstance(item, Exception):
                results[0] = LLMResponse(request_id="0", success=False, error=str(item))
            else:
                player_id, response = item
                results[player_id] = response

        return results

    def batch_inference_sync(self, requests: List[tuple]) -> Dict[int, LLMResponse]:
        """同步批量推理"""
        results = {}
        for player_id, messages in requests:
            try:
                result = self._sync_invoke(player_id, messages)
                results[player_id] = result
            except Exception as e:
                results[player_id] = LLMResponse(
                    request_id=str(player_id),
                    success=False,
                    error=str(e),
                )
        return results

    def stream_invoke(self, player_id: int, messages: List[Dict]) -> Iterator[str]:
        """流式调用（兼容player_agent接口）"""
        yield from self.stream(messages)

    async def _async_invoke(self, player_id: int, messages: List[Dict]) -> LLMResponse:
        """异步调用 - 修复: 使用新事件循环避免弃用警告"""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = asyncio.new_event_loop()
        return await loop.run_in_executor(
            None, self._sync_invoke, player_id, messages
        )

    def _sync_invoke(self, player_id: int, messages: List[Dict]) -> LLMResponse:
        """同步调用"""
        start_time = time.time()
        conn = None
        prompt_tokens = 0
        completion_tokens = 0
        success = False

        try:
            with self.semaphore:
                conn = self.get_connection()
                if not conn:
                    return LLMResponse(
                        request_id=str(player_id),
                        success=False,
                        error="获取连接超时",
                        duration=time.time() - start_time,
                    )

                conn.mark_busy()

                if HAS_LANGCHAIN:
                    from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
                    langchain_messages = []
                    prompt_parts = []

                    # 处理不同的消息格式
                    for msg in messages:
                        # 支持字典格式 {"role": ..., "content": ...}
                        if isinstance(msg, dict):
                            role = msg.get("role", "user")
                            content = msg.get("content", str(msg))
                        # 支持元组格式 ("role", "content")
                        elif isinstance(msg, (list, tuple)) and len(msg) >= 2:
                            role = msg[0]
                            content = msg[1]
                        else:
                            continue

                        prompt_parts.append(content)
                        if role == "system":
                            langchain_messages.append(SystemMessage(content=content))
                        elif role in ("ai", "assistant"):
                            langchain_messages.append(AIMessage(content=content))
                        else:
                            langchain_messages.append(HumanMessage(content=content))

                    # 拼接prompt文本用于token计算
                    prompt_text = "\n".join(prompt_parts)

                    response = conn.client.invoke(langchain_messages)
                    content = response.content if hasattr(response, "content") else str(response)

                    # Token计算
                    try:
                        import tiktoken
                        enc = tiktoken.encoding_for_model("gpt-4")
                        prompt_tokens = len(enc.encode(prompt_text))
                        completion_tokens = len(enc.encode(content))
                    except Exception:
                        # 粗略估算（中英文混合文本约1字符=4token）
                        prompt_tokens = len(prompt_text) // 4
                        completion_tokens = len(content) // 4

                    success = True
                else:
                    content = "LangChain未安装"

                conn.record_success()
                return LLMResponse(
                    request_id=str(player_id),
                    success=True,
                    content=content,
                    duration=time.time() - start_time,
                )

        except Exception as e:
            if conn:
                conn.record_failure()
            return LLMResponse(
                request_id=str(player_id),
                success=False,
                error=str(e),
                duration=time.time() - start_time,
            )

        finally:
            # 记录metrics日志
            if success:
                logger.info(f"LLM调用成功 | player={player_id} | prompt_tokens={prompt_tokens} | completion_tokens={completion_tokens} | latency_ms={int((time.time() - start_time) * 1000)}")
            else:
                logger.warning(f"LLM调用失败 | player={player_id} | latency_ms={int((time.time() - start_time) * 1000)}")
            if conn:
                conn.mark_free()
                self.return_connection(conn)

    def invoke(self, messages: List[Dict]) -> LLMResponse:
        """同步调用接口"""
        return self._sync_invoke(0, messages)

    def stream(self, messages: List[Dict]) -> Iterator[str]:
        """流式调用接口，返回生成器

        Args:
            messages: 消息列表

        Yields:
            str: 流式输出的文本片段
        """
        if not HAS_LANGCHAIN:
            yield "LangChain未安装"
            return

        conn = None
        try:
            conn = self.get_connection(timeout=60.0)
            if not conn:
                yield "获取连接超时"
                return

            from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
            langchain_messages = []

            for msg in messages:
                if isinstance(msg, dict):
                    role = msg.get("role", "user")
                    content = msg.get("content", str(msg))
                elif isinstance(msg, (list, tuple)) and len(msg) >= 2:
                    role = msg[0]
                    content = msg[1]
                else:
                    continue

                if role == "system":
                    langchain_messages.append(SystemMessage(content=content))
                elif role in ("ai", "assistant"):
                    langchain_messages.append(AIMessage(content=content))
                else:
                    langchain_messages.append(HumanMessage(content=content))

            # 流式调用
            for chunk in conn.client.stream(langchain_messages):
                if hasattr(chunk, "content") and chunk.content:
                    yield chunk.content

        except Exception as e:
            logger.error(f"LLM流式调用失败: {e}")
            yield f"错误: {e}"
        finally:
            if conn:
                conn.mark_free()
                self.return_connection(conn)


def get_llm_pool(pool_size: int = 3, max_concurrent_per_client: int = 5) -> LLMPool:
    """获取LLM连接池实例"""
    from lying_man.config import get_llm_config
    config_dict = get_llm_config()
    config = LLMConfig(
        provider=LLMProvider(config_dict.get('provider', 'vllm')),
        model=config_dict.get('model', 'qwen3.5'),
        base_url=config_dict.get('base_url', 'http://localhost:8000/v1'),
        api_key=config_dict.get('api_key', 'EMPTY'),
        temperature=config_dict.get('temperature', 0.7),
        timeout=config_dict.get('timeout', 120),
        max_model_len=config_dict.get('max_model_len', 102400),
    )
    pool = LLMPool(pool_size=pool_size, max_concurrent_per_client=max_concurrent_per_client, config=config)
    return pool


# 向后兼容
LLMConnectionPool = LLMPool
get_llm_executor = get_llm_pool
