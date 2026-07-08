"""Unit tests for lyingman.knowledge_base module."""
import pytest
import sys
import os
import tempfile
import shutil
import importlib.util

# Load knowledge_base directly to avoid __init__.py
LYINGMAN_DIR = os.path.join(os.path.dirname(__file__), "..", "lyingman")
spec = importlib.util.spec_from_file_location(
    "lyingman.knowledge_base",
    os.path.join(LYINGMAN_DIR, "knowledge_base.py"),
)
kb_mod = importlib.util.module_from_spec(spec)
sys.modules["lyingman.knowledge_base"] = kb_mod
spec.loader.exec_module(kb_mod)

KnowledgeBase = kb_mod.KnowledgeBase
KnowledgeItem = kb_mod.KnowledgeItem
GAME_REPLAYS = kb_mod.GAME_REPLAYS


@pytest.fixture
def tmp_kb_dir():
    d = tempfile.mkdtemp()
    yield d
    shutil.rmtree(d, ignore_errors=True)


class TestKnowledgeItem:
    def test_creation(self):
        item = KnowledgeItem(content="test", metadata={"key": "value"})
        assert item.content == "test"
        assert item.metadata["key"] == "value"
        assert item.embedding is None


class TestKnowledgeBase:
    def test_empty_on_init(self, tmp_kb_dir):
        kb = KnowledgeBase(data_dir=tmp_kb_dir)
        assert len(kb.items) == 0

    def test_add_and_get_all(self, tmp_kb_dir):
        kb = KnowledgeBase(data_dir=tmp_kb_dir)
        kb.add("item 1", {"type": "test"})
        kb.add("item 2", {"type": "test2"})

        all_items = kb.get_all()
        assert len(all_items) == 2
        assert all_items[0]["content"] == "item 1"
        assert all_items[1]["content"] == "item 2"

    def test_persistence(self, tmp_kb_dir):
        kb1 = KnowledgeBase(data_dir=tmp_kb_dir)
        kb1.add("persistent item", {"key": "val"})

        kb2 = KnowledgeBase(data_dir=tmp_kb_dir)
        assert len(kb2.items) == 1
        assert kb2.items[0].content == "persistent item"

    def test_clear(self, tmp_kb_dir):
        kb = KnowledgeBase(data_dir=tmp_kb_dir)
        kb.add("item 1")
        kb.add("item 2")
        kb.clear()

        assert len(kb.items) == 0
        kb2 = KnowledgeBase(data_dir=tmp_kb_dir)
        assert len(kb2.items) == 0

    def test_search_keyword_match(self, tmp_kb_dir):
        kb = KnowledgeBase(data_dir=tmp_kb_dir)
        kb.add("预言家是好人阵营的神职角色", {"role": "预言家"})
        kb.add("狼人是狼人阵营的角色", {"role": "狼人"})
        kb.add("平民没有技能", {"role": "平民"})

        results = kb.search("预言家")
        assert len(results) >= 1
        assert "预言家" in results[0]["content"]

    def test_search_returns_sorted_by_score(self, tmp_kb_dir):
        kb = KnowledgeBase(data_dir=tmp_kb_dir)
        kb.add("狼人 刀人", {"type": "strategy"})
        kb.add("狼人 悍跳 狼人 策略", {"type": "strategy"})

        results = kb.search("狼人")
        assert len(results) == 2
        assert results[0]["score"] >= results[1]["score"]

    def test_search_metadata_matching(self, tmp_kb_dir):
        kb = KnowledgeBase(data_dir=tmp_kb_dir)
        kb.add("some content", {"role": "预言家", "type": "guide"})

        results = kb.search("预言家")
        assert len(results) >= 1

    def test_search_no_match(self, tmp_kb_dir):
        kb = KnowledgeBase(data_dir=tmp_kb_dir)
        kb.add("hello world", {"key": "val"})

        results = kb.search("xyz_nonexistent")
        assert len(results) == 0

    def test_search_top_k(self, tmp_kb_dir):
        kb = KnowledgeBase(data_dir=tmp_kb_dir)
        for i in range(10):
            kb.add(f"item {i} with keyword", {})

        results = kb.search("keyword", top_k=3)
        assert len(results) == 3

    def test_add_without_metadata(self, tmp_kb_dir):
        kb = KnowledgeBase(data_dir=tmp_kb_dir)
        kb.add("no metadata")
        assert kb.items[0].metadata == {}


class TestGameReplays:
    def test_replays_nonempty(self):
        assert len(GAME_REPLAYS) > 0

    def test_replays_have_content_and_metadata(self):
        for replay in GAME_REPLAYS:
            assert "content" in replay
            assert "metadata" in replay
            assert isinstance(replay["content"], str)
            assert isinstance(replay["metadata"], dict)
            assert len(replay["content"]) > 0

    def test_replays_metadata_has_type(self):
        for replay in GAME_REPLAYS:
            assert "type" in replay["metadata"]
