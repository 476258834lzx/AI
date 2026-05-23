"""
重构后的PlayerAgent - 职责分离版本
将大型player_agent.py拆分为多个专注模块
"""
import asyncio
from typing import List, Dict, Optional, Any, AsyncIterator
from collections import deque
from lying_man.interfaces.llm_client import LLMClient, LLMMessage, LLMResponse
from lying_man.interfaces.role_strategy import RoleStrategy, GameContext


MAX_CONVERSATION_HISTORY = 50
MAX_SPEECH_TOKENS = 150


class ConversationManager:
    """对话管理器 - 负责对话历史管理"""

    def __init__(self, max_history: int = MAX_CONVERSATION_HISTORY):
        self.history: deque = deque(maxlen=max_history)

    def add_message(self, role: str, content: str):
        self.history.append({"role": role, "content": content})

    def get_messages(self) -> List[LLMMessage]:
        return [LLMMessage(role=m["role"], content=m["content"]) for m in self.history]

    def clear(self):
        self.history.clear()

    def get_context_summary(self, max_chars: int = 2000) -> str:
        full_context = "\n".join([f"{m['role']}: {m['content']}" for m in self.history])
        if len(full_context) <= max_chars:
            return full_context
        return full_context[-max_chars:]


class SpeechGenerator:
    """发言生成器"""

    def __init__(self, llm_client: LLMClient, strategy: RoleStrategy):
        self.llm_client = llm_client
        self.strategy = strategy

    async def generate_speech(self, ctx: GameContext, conversation: ConversationManager) -> str:
        messages = conversation.get_messages()
        role_prompt = self.strategy.get_role_prompt(ctx)
        messages.insert(0, LLMMessage(role="system", content=self.strategy.get_system_prompt()))
        messages.append(LLMMessage(role="user", content=role_prompt))
        response = await self.llm_client.invoke(messages)
        if response.success:
            return response.content
        return f"[生成失败: {response.error}]"


class VoteAnalyzer:
    """投票分析器"""

    def __init__(self, llm_client: LLMClient):
        self.llm_client = llm_client

    async def analyze_and_vote(self, candidates: List[int],
                               ctx: GameContext,
                               speeches: Dict[int, str]) -> Optional[int]:
        prompt = self._build_vote_prompt(candidates, speeches, ctx)
        response = await self.llm_client.invoke([
            LLMMessage(role="system", content="你是狼人杀游戏中的投票决策器。"),
            LLMMessage(role="user", content=prompt)
        ])
        if not response.success:
            import random
            return random.choice(candidates) if candidates else None
        return self._parse_vote(response.content, candidates)

    def _build_vote_prompt(self, candidates: List[int],
                           speeches: Dict[int, str],
                           ctx: GameContext) -> str:
        speech_summary = "\n".join([f"玩家{p}: {s}" for p, s in speeches.items()])
        return f"当前是第{ctx.current_day}天。\n候选人: {candidates}\n发言:\n{speech_summary}\n请选出最可能是狼人的玩家编号。"

    def _parse_vote(self, content: str, candidates: List[int]) -> Optional[int]:
        import re
        match = re.search(r'(\d+)', content)
        if match:
            target = int(match.group(1))
            if target in candidates:
                return target
        return None


class PlayerAgentRefactored:
    """重构后的玩家Agent"""

    def __init__(self, player_id: int, role_strategy: RoleStrategy, llm_client: LLMClient):
        self.player_id = player_id
        self.role_strategy = role_strategy
        self.llm_client = llm_client
        self.conversation = ConversationManager()
        self.speech_generator = SpeechGenerator(llm_client, role_strategy)
        self.vote_analyzer = VoteAnalyzer(llm_client)

    async def speak(self, ctx: GameContext, other_speeches: Dict[int, str] = None) -> str:
        if other_speeches:
            for pid, speech in other_speeches.items():
                self.conversation.add_message(f"玩家{pid}", speech)
        speech = await self.speech_generator.generate_speech(ctx, self.conversation)
        self.conversation.add_message(f"玩家{self.player_id}", speech)
        return speech

    async def vote(self, candidates: List[int], ctx: GameContext,
                   speeches: Dict[int, str]) -> Optional[int]:
        return await self.vote_analyzer.analyze_and_vote(candidates, ctx, speeches)

    @classmethod
    async def parallel_speak(cls, agents: List['PlayerAgentRefactored'],
                            ctx: GameContext) -> Dict[int, str]:
        """并行发言 - 真正的并行"""
        tasks = [agent.speak(ctx) for agent in agents]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        speeches = {}
        for i, agent in enumerate(agents):
            if isinstance(results[i], Exception):
                speeches[agent.player_id] = f"[错误: {results[i]}]"
            else:
                speeches[agent.player_id] = results[i]
        return speeches
