"""Unit tests for lyingman.config module."""
import pytest
from _test_helpers import config_mod

LLMProvider = config_mod.LLMProvider
LLM_CONFIG = config_mod.LLM_CONFIG
get_llm_config = config_mod.get_llm_config
get_embedding_config = config_mod.get_embedding_config
set_provider = config_mod.set_provider


class TestLLMProvider:
    def test_values(self):
        assert LLMProvider.VLLM.value == "vllm"
        assert LLMProvider.OLLAMA.value == "ollama"
        assert LLMProvider.SGLANG.value == "sglang"


class TestGetLLMConfig:
    def setup_method(self):
        set_provider(LLMProvider.VLLM)

    def test_vllm_config(self):
        set_provider(LLMProvider.VLLM)
        config = get_llm_config()
        assert config["provider"] == "vllm"
        assert "model" in config
        assert "base_url" in config
        assert "api_key" in config
        assert config["streaming"] is True

    def test_ollama_config(self):
        set_provider(LLMProvider.OLLAMA)
        config = get_llm_config()
        assert config["provider"] == "ollama"
        assert "model" in config
        assert "base_url" in config
        assert config["streaming"] is True

    def test_sglang_config(self):
        set_provider(LLMProvider.SGLANG)
        config = get_llm_config()
        assert config["provider"] == "sglang"
        assert "model" in config
        assert "base_url" in config
        assert config["streaming"] is True

    def test_temperature_in_config(self):
        config = get_llm_config()
        assert "temperature" in config
        assert isinstance(config["temperature"], (int, float))

    def test_timeout_in_config(self):
        config = get_llm_config()
        assert "timeout" in config
        assert config["timeout"] > 0


class TestGetEmbeddingConfig:
    def test_returns_model_and_url(self):
        config = get_embedding_config()
        assert "model" in config
        assert "base_url" in config


class TestSetProvider:
    def test_set_provider(self):
        original = LLM_CONFIG["provider"]
        set_provider(LLMProvider.OLLAMA)
        assert LLM_CONFIG["provider"] == LLMProvider.OLLAMA
        set_provider(original)
