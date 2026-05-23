"""
LLM客户端接口定义
定义LLM调用的抽象接口，支持多后端实现
"""
from abc import ABC, abstractmethod
from typing import Protocol, Any, AsyncIterator, List, Dict, Optional, runtime_checkable
from dataclasses import dataclass
from enum import Enum


class LLMProvider(Enum):
    """LLM提供者枚举"""
    VLLM = "vllm"
    OLLAMA = "ollama"
    SGLANG = "sglang"
    OPENAI = "openai"
    DUMMY = "dummy"


@dataclass
class LLMMessage:
    """标准化LLM消息格式"""
    role: str  # system, user, assistant
    content: str


@dataclass
class LLMResponse:
    """LLM响应"""
    success: bool
    content: str = ""
    error: Optional[str] = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: int = 0


@runtime_checkable
class LLMClient(Protocol):
    """LLM客户端协议"""

    async def invoke(self, messages: List[LLMMessage]) -> LLMResponse:
        """同步调用"""
        ...

    async def stream(self, messages: List[LLMMessage]) -> AsyncIterator[str]:
        """流式调用"""
        ...

    async def batch_invoke(self, requests: List[List[LLMMessage]]) -> List[LLMResponse]:
        """批量调用"""
        ...


class BaseLLMClient(ABC):
    """LLM客户端基类"""

    def __init__(self, model: str = "qwen3.5", temperature: float = 0.7,
                 timeout: int = 120, max_retries: int = 3):
        self.model = model
        self.temperature = temperature
        self.timeout = timeout
        self.max_retries = max_retries

    @abstractmethod
    async def invoke(self, messages: List[LLMMessage]) -> LLMResponse:
        """执行LLM调用"""
        pass

    @abstractmethod
    async def stream(self, messages: List[LLMMessage]) -> AsyncIterator[str]:
        """流式调用"""
        pass

    async def batch_invoke(self, requests: List[List[LLMMessage]]) -> List[LLMResponse]:
        """真正的批量并行调用"""
        import asyncio
        tasks = [self.invoke(msgs) for msgs in requests]
        return await asyncio.gather(*tasks, return_exceptions=True)
