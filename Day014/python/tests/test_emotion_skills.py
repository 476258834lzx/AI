"""Unit tests for lyingman.emotion_skills module."""
import pytest
from _test_helpers import emotion_skills_mod

SPEECH_STYLES = emotion_skills_mod.SPEECH_STYLES
EMOTIONS = emotion_skills_mod.EMOTIONS
STRATEGIES = emotion_skills_mod.STRATEGIES
EmotionSystem = emotion_skills_mod.EmotionSystem
EmotionSystemManager = emotion_skills_mod.EmotionSystemManager


class TestConstants:
    def test_speech_styles_nonempty(self):
        assert len(SPEECH_STYLES) > 0
        for key, style in SPEECH_STYLES.items():
            assert "name" in style
            assert "description" in style
            assert "weight" in style
            assert 0 <= style["weight"] <= 1

    def test_emotions_nonempty(self):
        assert len(EMOTIONS) > 0
        expected = {"joy", "anger", "sadness", "fear", "surprise", "disgust", "trust", "anticipation"}
        assert set(EMOTIONS.keys()) == expected

    def test_strategies_nonempty(self):
        assert len(STRATEGIES) > 0
        for key, strat in STRATEGIES.items():
            assert "name" in strat
            assert "description" in strat


class TestEmotionSystem:
    def test_default_init(self):
        es = EmotionSystem()
        assert es.primary_style == "rational"
        assert es.secondary_style is None
        for emotion, intensity in es.emotion_intensity.items():
            assert intensity == 0.5

    def test_custom_init(self):
        es = EmotionSystem(
            primary_style="agitation",
            secondary_style="pressure",
            emotion_tendency={"joy": 0.8},
            strategy_tendency={"bluff": 0.5},
        )
        assert es.primary_style == "agitation"
        assert es.secondary_style == "pressure"
        assert es.emotion_tendency["joy"] == 0.8

    def test_update_emotion_basic(self):
        es = EmotionSystem()
        es.update_emotion("joy", 0.2)
        assert es.emotion_intensity["joy"] == pytest.approx(0.7)

    def test_update_emotion_clamped_high(self):
        es = EmotionSystem()
        es.emotion_intensity["joy"] = 0.9
        es.update_emotion("joy", 0.5)  # delta clamped to 0.3
        assert es.emotion_intensity["joy"] == pytest.approx(1.0)

    def test_update_emotion_clamped_low(self):
        es = EmotionSystem()
        es.emotion_intensity["joy"] = 0.1
        es.update_emotion("joy", -0.5)  # delta clamped to -0.3
        assert es.emotion_intensity["joy"] == pytest.approx(0.0)

    def test_update_emotion_bounds(self):
        es = EmotionSystem()
        es.emotion_intensity["joy"] = 0.0
        es.update_emotion("joy", -0.2)
        assert es.emotion_intensity["joy"] == 0.0

        es.emotion_intensity["joy"] = 1.0
        es.update_emotion("joy", 0.2)
        assert es.emotion_intensity["joy"] == 1.0

    def test_update_emotion_unknown_ignored(self):
        es = EmotionSystem()
        es.update_emotion("nonexistent", 0.5)

    def test_get_speech_prompt_basic(self):
        es = EmotionSystem(primary_style="rational")
        prompt = es.get_speech_prompt({})
        assert "理性型" in prompt

    def test_get_speech_prompt_with_secondary(self):
        es = EmotionSystem(primary_style="rational", secondary_style="agitation")
        prompt = es.get_speech_prompt({})
        assert "理性型" in prompt
        assert "煽动型" in prompt

    def test_get_speech_prompt_active_emotions(self):
        es = EmotionSystem()
        es.emotion_intensity["anger"] = 0.9
        prompt = es.get_speech_prompt({})
        assert "愤怒" in prompt

    def test_get_speech_prompt_no_active_emotions(self):
        es = EmotionSystem()
        prompt = es.get_speech_prompt({})
        assert "当前情绪状态" not in prompt

    def test_generate_speech_with_emotion(self):
        es = EmotionSystem()
        result = es.generate_speech_with_emotion("我觉得3号是狼人", "anger")
        assert "真是气死我了！" in result

    def test_generate_speech_no_emotion(self):
        es = EmotionSystem()
        result = es.generate_speech_with_emotion("我觉得3号是狼人")
        assert result == "我觉得3号是狼人"

    def test_generate_speech_strips_think_tags(self):
        es = EmotionSystem()
        result = es.generate_speech_with_emotion("<think>internal</think>我觉得3号是狼人")
        assert "<think>" not in result
        assert "我觉得3号是狼人" in result

    def test_generate_speech_strips_im_end(self):
        es = EmotionSystem()
        result = es.generate_speech_with_emotion("hello<|im_end|>")
        assert "<|im_end|>" not in result

    def test_generate_speech_no_duplicate_prefix(self):
        es = EmotionSystem()
        result = es.generate_speech_with_emotion("太好了！已经投票了", "joy")
        assert result.count("太好了！") == 1

    def test_choose_strategy_wolf_day1(self):
        es = EmotionSystem()
        context = {"day": 1, "is_wolf": True, "prophet_alive": True}
        strategy = es.choose_strategy(context)
        assert strategy in STRATEGIES

    def test_choose_strategy_wolf_later(self):
        es = EmotionSystem()
        context = {"day": 3, "is_wolf": True, "prophet_alive": True}
        strategy = es.choose_strategy(context)
        assert strategy in STRATEGIES

    def test_choose_strategy_good_prophet_alive(self):
        es = EmotionSystem()
        context = {"day": 2, "is_wolf": False, "prophet_alive": True}
        strategy = es.choose_strategy(context)
        assert strategy in STRATEGIES

    def test_choose_strategy_good_prophet_dead(self):
        es = EmotionSystem()
        context = {"day": 2, "is_wolf": False, "prophet_alive": False}
        strategy = es.choose_strategy(context)
        assert strategy in STRATEGIES

    def test_choose_strategy_with_tendency(self):
        es = EmotionSystem(strategy_tendency={"bluff": 10.0})
        context = {"day": 1, "is_wolf": True}
        results = [es.choose_strategy(context) for _ in range(50)]
        assert "bluff" in results


class TestEmotionSystemManager:
    def test_get_creates_default(self):
        mgr = EmotionSystemManager()
        es = mgr.get(1)
        assert isinstance(es, EmotionSystem)
        assert es.primary_style == "rational"

    def test_get_returns_same_instance(self):
        mgr = EmotionSystemManager()
        es1 = mgr.get(1)
        es2 = mgr.get(1)
        assert es1 is es2

    def test_create(self):
        mgr = EmotionSystemManager()
        es = mgr.create(1, primary_style="agitation", secondary_style="pressure")
        assert es.primary_style == "agitation"
        assert es.secondary_style == "pressure"
        assert mgr.get(1) is es

    def test_clear(self):
        mgr = EmotionSystemManager()
        mgr.get(1)
        mgr.get(2)
        mgr.clear()
        es = mgr.get(1)
        assert es.primary_style == "rational"
