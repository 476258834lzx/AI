"""
LLM适配器实现
基于LangChain的LLM客户端实现
"""
import time
import asyncio
from typing import List, Dict, Any, Optional, AsyncIterator
from lying_man.interfaces.llm_client import BaseLLMClient, LLMMessage, LLMResponse, LLMProvider

try:
    from langchain_ollama import ChatOllama
    from langchain_openai import ChatOpenAI
    from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
    HAS_LANGCHAIN = True
except ImportError:
    HAS_LANGCHAIN = False


class LangChainLLMAdapter(BaseLLMClient):
    """基于LangChain的LLM适配器"""

    def __init__(self, provider: LLMProvider, model: str, base_url: str,
                 api_key: str = "EMPTY", temperature: float = 0.7,
                 timeout: int = 120, max_retries: int = 3):
        super().__init__(model, temperature, timeout, max_retries)
        self.provider = provider
        self.base_url = base_url
        self.api_key = api_key
        self._client = None
        self._init_client()

    def _init_client(self):
        if not HAS_LANGCHAIN:
            return
        if self.provider in [LLMProvider.VLLM, LLMProvider.SGLANG, LLMProvider.OPENAI]:
            self._client = ChatOpenAI(
                model=self.model,
                base_url=self.base_url,
                api_key=self.api_key,
                temperature=self.temperature,
                timeout=self.timeout,
                max_tokens=8192,
            )
        else:
            self._client = ChatOllama(
                model=self.model,
                base_url=self.base_url,
                temperature=self.temperature,
                timeout=self.timeout,
                keep_alive="5m",
            )

    def _to_langchain_messages(self, messages: List[LLMMessage]) -> List:
        lc_messages = []
        for msg in messages:
            if msg.role == "system":
                lc_messages.append(SystemMessage(content=msg.content))
            elif msg.role in ("ai", "assistant"):
                lc_messages.append(AIMessage(content=msg.content))
            else:
                lc_messages.append(HumanMessage(content=msg.content))
        return lc_messages

    async def invoke(self, messages: List[LLMMessage]) -> LLMResponse:
        start_time = time.time()
        if not HAS_LANGCHAIN or not self._client:
            return LLMResponse(success=False, error="LangChain未安装", latency_ms=0)
        try:
            lc_messages = self._to_langchain_messages(messages)
            loop = asyncio.get_event_loop()
            response = await loop.run_in_executor(None, self._client.invoke, lc_messages)
            content = response.content if hasattr(response, "content") else str(response)
            total_text = " ".join([m.content for m in lc_messages])
            return LLMResponse(
                success=True, content=content,
                prompt_tokens=len(total_text) // 4,
                completion_tokens=len(content) // 4,
                latency_ms=int((time.time() - start_time) * 1000)
            )
        except Exception as e:
            return LLMResponse(success=False, error=str(e), latency_ms=int((time.time() - start_time) * 1000))

    async def stream(self, messages: List[LLMMessage]) -> AsyncIterator[str]:
        if not HAS_LANGCHAIN or not self._client:
            yield "LangChain未安装"
            return
        try:
            lc_messages = self._to_langchain_messages(messages)
            loop = asyncio.get_event_loop()
            for chunk in await loop.run_in_executor(None, lambda: list(self._client.stream(lc_messages))):
                if hasattr(chunk, "content") and chunk.content:
                    yield chunk.content
        except Exception as e:
            yield f"错误: {e}"


class DummyLLMClient(BaseLLMClient):
    """用于测试的Dummy LLM客户端"""

    async def invoke(self, messages: List[LLMMessage]) -> LLMResponse:
        last_msg = messages[-1].content if messages else ""
        return LLMResponse(
            success=True,
            content=f"[模拟响应: {last_msg[:50]}...]",
            prompt_tokens=len(last_msg) // 4,
            completion_tokens=10,
            latency_ms=10
        )

    async def stream(self, messages: List[LLMMessage]) -> AsyncIterator[str]:
        yield "[模拟流式响应]"
