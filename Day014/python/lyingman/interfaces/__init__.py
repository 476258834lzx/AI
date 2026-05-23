"""接口层"""
from lying_man.interfaces.llm_client import LLMClient, LLMProvider, LLMMessage, LLMResponse, BaseLLMClient
from lying_man.interfaces.role_strategy import RoleStrategy, RoleType, GameContext, Action, StrategyFactory
from lying_man.interfaces.llm_adapter import LangChainLLMAdapter, DummyLLMClient

__all__ = [
    "LLMClient",
    "LLMProvider",
    "LLMMessage",
    "LLMResponse",
    "BaseLLMClient",
    "RoleStrategy",
    "RoleType",
    "GameContext",
    "Action",
    "StrategyFactory",
    "LangChainLLMAdapter",
    "DummyLLMClient",
]
