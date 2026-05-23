"""LLM模型配置"""
import os
from enum import Enum


class LLMProvider(Enum):
    """LLM提供者枚举"""
    VLLM = "vllm"
    OLLAMA = "ollama"
    SGLANG = "sglang"
    OPENAI = "openai"


LLM_CONFIG = {
    "provider": LLMProvider.VLLM,
    "model": "/data/Workspace/models/Qwen/Qwen3-8B",
    "model_path": "/data/Workspace/models/Qwen/Qwen3-8B",
    "base_url": os.getenv("VLLM_BASE_URL", "http://localhost:8000/v1"),
    "api_key": os.getenv("LLM_API_KEY", "EMPTY"),
    "embedding_model": "bge-m3",
    "embedding_url": os.getenv("EMBEDDING_URL", "http://localhost:11434"),
    "temperature": 0.7,
    "timeout": 120,
    "max_model_len": 32768,  # 最大上下文长度
}


def get_llm_config():
    provider = LLM_CONFIG["provider"]
    timeout = LLM_CONFIG.get("timeout", 120)
    max_model_len = LLM_CONFIG.get("max_model_len", 102400)

    if provider == LLMProvider.VLLM:
        return {
            "model": LLM_CONFIG["model"],
            "base_url": LLM_CONFIG["base_url"],
            "api_key": LLM_CONFIG["api_key"],
            "temperature": LLM_CONFIG["temperature"],
            "timeout": timeout,
            "max_model_len": max_model_len,
            "streaming": True,
            "provider": "vllm",
        }
    elif provider == LLMProvider.OLLAMA:
        return {
            "model": "qwen3.5",
            "base_url": os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
            "temperature": LLM_CONFIG["temperature"],
            "timeout": timeout,
            "streaming": True,
            "provider": "ollama",
        }
    elif provider == LLMProvider.SGLANG:
        return {
            "model": LLM_CONFIG["model"],
            "base_url": os.getenv("SGLANG_BASE_URL", "http://localhost:30000/v1"),
            "api_key": LLM_CONFIG["api_key"],
            "temperature": LLM_CONFIG["temperature"],
            "timeout": timeout,
            "max_model_len": max_model_len,
            "streaming": True,
            "provider": "sglang",
        }
    elif provider == LLMProvider.OPENAI:
        return {
            "model": os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            "base_url": os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
            "api_key": os.getenv("OPENAI_API_KEY", ""),
            "temperature": LLM_CONFIG["temperature"],
            "timeout": timeout,
            "streaming": True,
            "provider": "openai",
        }
    else:
        raise ValueError(f"Unknown provider: {provider}")


def get_embedding_config():
    return {
        "model": LLM_CONFIG["embedding_model"],
        "base_url": LLM_CONFIG["embedding_url"],
    }


def set_provider(provider: LLMProvider):
    """设置LLM提供者"""
    LLM_CONFIG["provider"] = provider