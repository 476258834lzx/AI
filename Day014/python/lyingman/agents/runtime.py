"""Agent decision runtimes for Werewolf players.

The rule engine remains deterministic and never lets an LLM decide deaths,
visibility, camps or win conditions.  This module restores the product-facing
multi-agent layer: each player agent receives only its own player-scoped
snapshot context and returns a structured ``AgentDecision`` that the engine then
validates through legal candidates.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Optional, TypedDict

from lyingman.engine.models import GameAction, Phase, ROLE_META, RoleType
from .personas import persona_for_player


DEFAULT_QWEN_MODEL_PATH = "/data/Workspace/models/Qwen/Qwen3-8B"
WOLF_ROLES = {RoleType.WEREWOLF, RoleType.WOLF_KING, RoleType.WHITE_WOLF_KING, RoleType.WOLF_BEAUTY, RoleType.EVIL_KNIGHT}

PHASE_LABELS = {
    Phase.CUPID_LINK: "丘比特连链",
    Phase.WILD_CHILD_IDOL: "野孩子选择偶像",
    Phase.WOLF_CHAT: "狼人夜聊商讨刀人",
    Phase.WOLF_BEAUTY: "狼美人魅惑",
    Phase.SEER_CHECK: "预言家查验",
    Phase.WITCH_HEAL: "女巫救人",
    Phase.WITCH_POISON: "女巫毒人",
    Phase.GUARDIAN_PROTECT: "守卫守护",
    Phase.FLUTIST_CHARM: "吹笛人迷惑",
    Phase.HUNTER_CHOICE: "猎人选择枪杀目标",
    Phase.NIGHT_SETTLE: "夜晚结算",
    Phase.DEATH_SHOT: "死亡开枪",
    Phase.SHERIFF_ELECTION: "警长竞选报名",
    Phase.SHERIFF_SPEECH: "警上竞选发言",
    Phase.SHERIFF_VOTE: "警下投票确认警徽",
    Phase.DAY_SPEECH: "日常发言",
    Phase.DAY_VOTE: "日常投票",
    Phase.LAST_WORDS: "遗言",
    Phase.BADGE_TRANSFER: "警徽移交",
    Phase.GAME_OVER: "游戏结束",
}

ROLE_STRATEGIES = {
    RoleType.PROPHET: "你可以围绕查验信息推进，但除非时机合适，不要无脑裸跳。若报查验，要给出清晰警徽流和站边逻辑。",
    RoleType.WITCH: "你的身份要隐藏。根据银水、刀口和发言判断轮次，毒药谨慎，不主动暴露女巫身份。",
    RoleType.HUNTER: "保持有压迫感但不轻易暴露身份。被强推时用逻辑找狼坑，死亡枪目标要慎重。",
    RoleType.IDIOT: "保持自然发言，被抗推时再考虑翻牌逻辑。不要主动暴露。",
    RoleType.GUARDIAN: "隐藏身份，通过发言判断守护优先级。守卫不知道刀口，不能假装知道刀口。",
    RoleType.KNIGHT: "观察发言找高置信狼位，白天技能要慎重。不要轻易暴露身份。",
    RoleType.VILLAGER: "你没有技能，重点是盘发言、票型和逻辑，不乱跳身份。",
    RoleType.WEREWOLF: "你必须隐藏狼人身份，像好人一样发言。可悍跳、倒钩、潜水或冲票，夜间与狼队统一刀口。",
    RoleType.WOLF_KING: "你必须隐藏狼人身份。白天像好人分析，必要时强势带节奏；死亡枪目标优先关键神职。",
    RoleType.WHITE_WOLF_KING: "你必须隐藏狼人身份。关键白天可自爆带走关键神职，但发言阶段先争取误导好人。",
    RoleType.WOLF_BEAUTY: "你必须隐藏狼人身份。夜晚魅惑关键位置，白天避免暴露狼美人视角。",
    RoleType.EVIL_KNIGHT: "你必须隐藏狼人身份。你不能自爆，夜间免伤且不怕毒，发言可强势但不要说出机制底牌。",
    RoleType.CUPID: "你知道链子信息。按链子类型调整目标：人人链帮好人，人狼链保护第三方控场，狼狼链丘比特按好人目标推进。",
    RoleType.WILD_CHILD: "你跟随偶像阵营，偶像死亡后变狼。发言要保护自己的长期胜利路径，不主动暴露。",
    RoleType.FLUTIST: "你的目标是迷惑所有存活玩家。白天保持低调，夜晚优先迷惑关键投票位。",
    RoleType.BOMBER: "隐藏中立身份，避免被毒或枪带走；若被狼刀或被放逐，尽量让爆炸收益最大化。",
}

SPEECH_STYLES = [
    ("理性型", "逻辑清晰，逐点拆解，少情绪多事实"),
    ("煽动型", "有感染力，善于号票和制造共识"),
    ("压力型", "敢于质疑，追问矛盾，不怕对抗"),
    ("表演型", "语气自然，有身份伪装和临场感"),
    ("谨慎型", "留余地，重视风险，避免过度暴露"),
]


class AgentGraphState(TypedDict, total=False):
    context: "RuntimeContext"
    messages: list[dict[str, str]]
    raw: str
    decision: "AgentDecision"


@dataclass(slots=True)
class RuntimeContext:
    player_id: int
    role: RoleType
    phase: Phase
    day: int
    public_state: str
    private_message: str
    target_candidates: list[int]
    game_id: str = ""
    wolf_chat_history: list[str] = field(default_factory=list)
    player_name: str = ""
    players_summary: str = ""
    recent_speeches: list[str] = field(default_factory=list)
    recent_events: list[str] = field(default_factory=list)
    votes_summary: str = ""
    allowed_action_types: list[str] = field(default_factory=list)


@dataclass(slots=True)
class AgentDecision:
    action_type: str = "submit"
    target_id: Optional[int] = None
    target_ids: list[int] = field(default_factory=list)
    content: str = ""
    reason: str = ""
    source: str = "heuristic"

    def summary(self, actor_id: Optional[int]) -> dict[str, Any]:
        return {
            "actor_id": actor_id,
            "action_type": self.action_type,
            "target_id": self.target_id,
            "target_ids": list(self.target_ids),
            "content": guard_agent_text(self.content),
            "reason": guard_agent_text(self.reason, fallback="按公开信息和当前阶段候选目标做出的策略选择。"),
            "source": self.source,
        }

    def to_action(self, actor_id: Optional[int]) -> GameAction:
        return GameAction(
            actor_id=actor_id,
            action_type=self.action_type,
            target_id=self.target_id,
            target_ids=list(self.target_ids),
            content=self.content,
            extra={"agent_decision": self.summary(actor_id)},
        )


SENSITIVE_DISCLOSURE_PATTERNS = [
    re.compile(pattern, flags=re.IGNORECASE)
    for pattern in [
        r"<\s*/?\s*think\b",
        r"作为一个狼人",
        r"我是狼人",
        r"我是狼",
        r"我的真实身份是",
        r"我的秘密身份",
        r"我的底牌是",
        r"我知道自己是狼人",
    ]
]


def guard_agent_text(text: str, fallback: str = "我先按公开信息盘逻辑，这轮重点看发言和票型的矛盾。") -> str:
    """Remove model-only reasoning and replace obvious identity leaks."""
    cleaned = _clean_model_text(text)
    if any(pattern.search(cleaned) for pattern in SENSITIVE_DISCLOSURE_PATTERNS):
        return fallback
    return cleaned


@dataclass(slots=True)
class LLMRuntimeConfig:
    mode: str = "auto"
    base_url: str = "http://127.0.0.1:8000/v1"
    model: str = DEFAULT_QWEN_MODEL_PATH
    api_key: str = "EMPTY"
    temperature: float = 0.65
    max_tokens: int = 512
    timeout: float = 8.0
    failure_cooldown: float = 30.0
    enable_thinking: bool = False
    require_llm: bool = False
    framework: str = "openai_agents"

    @classmethod
    def from_env(cls) -> "LLMRuntimeConfig":
        model = os.getenv("LYINGMAN_LLM_MODEL") or os.getenv("LLM_MODEL")
        if not model:
            model = DEFAULT_QWEN_MODEL_PATH if os.path.isdir(DEFAULT_QWEN_MODEL_PATH) else "Qwen3-8B"
        return cls(
            mode=(os.getenv("LYINGMAN_AGENT_RUNTIME") or os.getenv("AGENT_RUNTIME") or "auto").lower(),
            base_url=(os.getenv("LYINGMAN_LLM_BASE_URL") or os.getenv("LLM_BASE_URL") or "http://127.0.0.1:8000/v1").rstrip("/"),
            model=model,
            api_key=os.getenv("LYINGMAN_LLM_API_KEY") or os.getenv("LLM_API_KEY") or "EMPTY",
            temperature=float(os.getenv("LYINGMAN_LLM_TEMPERATURE", "0.65")),
            max_tokens=int(os.getenv("LYINGMAN_LLM_MAX_TOKENS", "512")),
            timeout=float(os.getenv("LYINGMAN_LLM_TIMEOUT", "8")),
            failure_cooldown=float(os.getenv("LYINGMAN_LLM_FAILURE_COOLDOWN", "30")),
            enable_thinking=os.getenv("LYINGMAN_LLM_ENABLE_THINKING", "0").lower() in {"1", "true", "yes", "on"},
            require_llm=os.getenv("LYINGMAN_REQUIRE_LLM", "0").lower() in {"1", "true", "yes", "on"},
            framework=(os.getenv("LYINGMAN_AGENT_FRAMEWORK") or os.getenv("AGENT_FRAMEWORK") or "openai_agents").lower(),
        )


class OpenAICompatibleLLMClient:
    """Tiny stdlib OpenAI-compatible client for local vLLM/SGLang servers."""

    def __init__(self, config: LLMRuntimeConfig):
        self.config = config
        self.last_error = ""
        self.last_success_at: Optional[float] = None
        self._disabled_until = 0.0

    def chat(self, messages: list[dict[str, str]]) -> str:
        now = time.time()
        if now < self._disabled_until:
            raise RuntimeError(self.last_error or "LLM client is cooling down after a failed call")
        payload = {
            "model": self.config.model,
            "messages": messages,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": self.config.enable_thinking},
        }
        request = urllib.request.Request(
            f"{self.config.base_url}/chat/completions",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.config.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.config.timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
            content = body["choices"][0]["message"]["content"]
            self.last_success_at = time.time()
            self.last_error = ""
            return str(content)
        except Exception as exc:  # pragma: no cover - network failures vary by environment
            self.last_error = str(exc)
            self._disabled_until = time.time() + self.config.failure_cooldown
            raise


    def health_check(self) -> dict[str, Any]:
        request = urllib.request.Request(f"{self.config.base_url}/models", method="GET")
        try:
            with urllib.request.urlopen(request, timeout=min(self.config.timeout, 2.0)) as response:
                body = json.loads(response.read().decode("utf-8"))
            models = [str(item.get("id")) for item in body.get("data", []) if isinstance(item, dict)]
            return {
                "ready": bool(models),
                "models": models,
                "configured_model_available": self.config.model in models if models else False,
                "checked_at": time.time(),
                "error": "",
            }
        except Exception as exc:  # pragma: no cover - depends on local service state
            return {
                "ready": False,
                "models": [],
                "configured_model_available": False,
                "checked_at": time.time(),
                "error": str(exc),
            }

    def status(self) -> dict[str, Any]:
        health = self.health_check()
        return {
            "base_url": self.config.base_url,
            "model": self.config.model,
            "last_error": self.last_error,
            "last_success_at": self.last_success_at,
            "cooling_down": time.time() < self._disabled_until,
            "enable_thinking": self.config.enable_thinking,
            "health": health,
        }


class PlayerMemoryBank:
    """Small per-player memory so agents can keep a consistent voice."""

    def __init__(self) -> None:
        self._history: dict[tuple[str, int], list[str]] = {}

    def profile_for(self, player_id: int) -> tuple[str, str]:
        persona = persona_for_player(player_id)
        return persona.name, persona.speech_style

    def remember(self, game_id: str, player_id: int, text: str) -> None:
        if not text:
            return
        history = self._history.setdefault((game_id, player_id), [])
        history.append(text)
        del history[:-8]

    def recent(self, game_id: str, player_id: int) -> list[str]:
        return list(self._history.get((game_id, player_id), []))


class HeuristicAgentRuntime:
    """Dependency-free fallback runtime used by tests and local demos."""

    def decide(self, context: RuntimeContext) -> AgentDecision:
        candidates = list(context.target_candidates)
        target = candidates[0] if candidates else None
        phase = context.phase
        role = context.role

        if phase == Phase.SHERIFF_ELECTION:
            if context.player_id in candidates and role in {RoleType.PROPHET, RoleType.KNIGHT, RoleType.WEREWOLF, RoleType.WHITE_WOLF_KING}:
                return AgentDecision(target_id=context.player_id, target_ids=[context.player_id], content="我选择上警，争取拿警徽带队。")
            return AgentDecision(action_type="skip", content="不上警，警下听发言投票。")
        if phase in {Phase.SHERIFF_VOTE, Phase.DAY_VOTE}:
            return AgentDecision(target_id=target, content=f"投给{target}号。" if target is not None else "弃票。")
        if phase == Phase.CUPID_LINK:
            return AgentDecision(target_ids=candidates[:2], content="选择两名玩家成为恋人。")
        if phase == Phase.WILD_CHILD_IDOL:
            return AgentDecision(target_id=target, content="选择一个稳定偶像。")
        if phase == Phase.WOLF_CHAT:
            return AgentDecision(target_id=target, content="我建议先刀公开威胁最高的位置，白天统一往焦点位施压。")
        if phase == Phase.WOLF_BEAUTY:
            return AgentDecision(target_id=target, content="魅惑一个关键位置。")
        if phase in {Phase.SEER_CHECK, Phase.WITCH_POISON, Phase.GUARDIAN_PROTECT, Phase.HUNTER_CHOICE}:
            return AgentDecision(target_id=target, content="按候选目标执行夜间动作。")
        if phase == Phase.DEATH_SHOT:
            return AgentDecision(target_id=target, content="死亡开枪带走最高威胁目标。")
        if phase == Phase.FLUTIST_CHARM:
            return AgentDecision(target_ids=candidates[:2], content="迷惑两名玩家。")
        if phase == Phase.WITCH_HEAL:
            return AgentDecision(target_id=target, content="若可救则救刀口。")
        if phase in {Phase.DAY_SPEECH, Phase.SHERIFF_SPEECH}:
            return AgentDecision(content=self._speech(role, candidates))
        if phase == Phase.LAST_WORDS:
            return AgentDecision(content="遗言结束，请大家按票型和发言继续盘。")
        if phase == Phase.BADGE_TRANSFER:
            return AgentDecision(target_id=target, content="警徽移交给更可信的位置。")
        return AgentDecision(target_id=target, content="跳过。")

    def _speech(self, role: RoleType, candidates: list[int]) -> str:
        focus = f"{candidates[0]}号" if candidates else "前置位"
        if role in WOLF_ROLES:
            return f"我先压一下{focus}，这轮发言落点太虚，像在顺公共节奏找安全位。"
        if role == RoleType.PROPHET:
            return f"我会围绕验人和票型推进，{focus}这个位置需要给出更明确的站边逻辑。"
        return f"我先看{focus}，他的发言和票型需要继续对齐，别只给态度不给事实。"


class MultiAgentRuntime:
    """LLM-backed player-agent runtime with safe heuristic fallback."""

    def __init__(
        self,
        config: Optional[LLMRuntimeConfig] = None,
        client: Optional[OpenAICompatibleLLMClient] = None,
        fallback: Optional[HeuristicAgentRuntime] = None,
        framework: str = "direct",
    ) -> None:
        self.config = config or LLMRuntimeConfig.from_env()
        self.client = client or OpenAICompatibleLLMClient(self.config)
        self.fallback = fallback or HeuristicAgentRuntime()
        self.framework = framework
        self.memory = PlayerMemoryBank()
        self.decision_count = 0
        self.llm_decision_count = 0
        self.fallback_count = 0
        self.last_decision_source = ""
        self.last_decision_at: Optional[float] = None
        self.last_fallback_reason = ""

    def decide(self, context: RuntimeContext) -> AgentDecision:
        self.decision_count += 1
        self.last_decision_at = time.time()
        if self.config.mode == "heuristic":
            decision = self.fallback.decide(context)
            decision.source = "heuristic"
            self.last_decision_source = decision.source
            return decision
        try:
            decision = self._llm_decision(context)
            decision.source = "llm"
            self.llm_decision_count += 1
            self.last_decision_source = decision.source
            self.last_fallback_reason = ""
            self.memory.remember(context.game_id, context.player_id, decision.content)
            return decision
        except Exception as exc:
            self.fallback_count += 1
            self.last_decision_source = "llm_required_error" if self.config.require_llm else "heuristic_fallback"
            self.last_fallback_reason = str(exc)
            if self.config.require_llm:
                raise RuntimeError(f"vLLM required but unavailable: {exc}") from exc
            fallback = self.fallback.decide(context)
            fallback.source = "heuristic_fallback"
            fallback.reason = f"LLM unavailable: {exc}"
            return fallback

    def _llm_decision(self, context: RuntimeContext) -> AgentDecision:
        messages = self._build_messages(context)
        raw = self.client.chat(messages)
        return self._parse_decision(raw, context)

    def decide_many(self, contexts: list[RuntimeContext], max_workers: Optional[int] = None) -> dict[int, AgentDecision]:
        if not contexts:
            return {}
        workers = max_workers or min(len(contexts), int(os.getenv("LYINGMAN_AGENT_PARALLELISM", "4")))
        if workers <= 1:
            return {ctx.player_id: self.decide(ctx) for ctx in contexts}
        results: dict[int, AgentDecision] = {}
        with ThreadPoolExecutor(max_workers=workers) as executor:
            future_map = {executor.submit(self.decide, ctx): ctx for ctx in contexts}
            for future in as_completed(future_map):
                ctx = future_map[future]
                try:
                    results[ctx.player_id] = future.result()
                except Exception as exc:
                    if self.config.require_llm:
                        raise
                    fallback = self.fallback.decide(ctx)
                    fallback.source = "heuristic_fallback"
                    fallback.reason = str(exc)
                    results[ctx.player_id] = fallback
        return results

    def status(self) -> dict[str, Any]:
        llm_status = self.client.status()
        health = llm_status.get("health", {})
        vllm_ready = bool(health.get("ready")) and not bool(llm_status.get("cooling_down"))
        return {
            "runtime": "multi_agent",
            "mode": self.config.mode,
            "framework": self.framework,
            "require_llm": self.config.require_llm,
            "llm": llm_status,
            "fallback": "disabled" if self.config.require_llm else "heuristic",
            "stats": {
                "decision_count": self.decision_count,
                "llm_decision_count": self.llm_decision_count,
                "fallback_count": self.fallback_count,
                "last_decision_source": self.last_decision_source,
                "last_decision_at": self.last_decision_at,
                "last_fallback_reason": self.last_fallback_reason,
            },
            "product_loop": {
                "driver": "vllm" if self.config.require_llm else "vllm_with_heuristic_fallback",
                "agent_framework": self.framework,
                "framework_ready": True,
                "vllm_ready": vllm_ready,
                "vllm_required": self.config.require_llm,
                "model": self.config.model,
                "base_url": self.config.base_url,
            },
        }

    def _build_messages(self, context: RuntimeContext) -> list[dict[str, str]]:
        role_name = ROLE_META[context.role].display_name
        style_name, style_desc = self.memory.profile_for(context.player_id)
        phase_label = PHASE_LABELS.get(context.phase, context.phase.value)
        strategy = ROLE_STRATEGIES.get(context.role, "隐藏身份，围绕当前局势做最有利的发言和行动。")
        target_rule = self._target_rule(context.phase)
        history = "\n".join(self.memory.recent(context.game_id, context.player_id)) or "无"
        wolf_history = "\n".join(_clip_lines(context.wolf_chat_history[-8:])) or "无"
        speeches = "\n".join(_clip_lines(context.recent_speeches[-10:])) or "无"
        events = "\n".join(_clip_lines(context.recent_events[-10:])) or "无"
        actions = ", ".join(context.allowed_action_types or ["submit", "skip"])

        system = f"""/no_think
你是狼人杀多 Agent 对局中的 {context.player_id} 号玩家。你必须像真实玩家一样发言和决策。
你的秘密身份是【{role_name}】，不要在不合适的时机暴露；狼人必须伪装成好人。
当前发言风格：【{style_name}】{style_desc}。
角色策略：{strategy}

硬性边界：
1. 你只能使用给定候选目标，不能编造玩家编号。
2. 你只能根据自己的私有信息、公开事件、公开发言和可见狼聊决策，不能假装知道上帝视角。
3. 守卫永远不知道刀口；女巫只有私有信息写明刀口时才知道刀口。
4. 输出必须是严格 JSON，不要输出 Markdown，不要解释 JSON 外的文字。
5. 禁止输出 <think>、思考过程、推理草稿；只给最终 JSON。
"""
        user = f"""当前阶段：第{context.day}天 - {phase_label} ({context.phase.value})
你的私有信息：
{context.private_message or '无'}

玩家与公开状态：
{context.players_summary or context.public_state or '无'}

最近公开事件：
{events}

最近发言：
{speeches}

票型摘要：
{context.votes_summary or '无'}

你可见的狼聊/团队记录：
{wolf_history}

你的个人记忆：
{history}

合法 action_type：{actions}
合法 target_candidates：{context.target_candidates}
{target_rule}

请直接输出 JSON，禁止输出 <think> 或任何 JSON 外文本。字段固定为：
{{"action_type":"submit|skip|withdraw|challenge|self_destruct", "target_id":数字或null, "target_ids":[数字], "content":"50-120字中文发言/夜聊/理由", "reason":"一句话说明"}}
"""
        return [{"role": "system", "content": system}, {"role": "user", "content": user}]

    def _target_rule(self, phase: Phase) -> str:
        if phase == Phase.CUPID_LINK:
            return "本阶段 target_ids 必须尽量选择两名恋人。"
        if phase == Phase.FLUTIST_CHARM:
            return "本阶段 target_ids 尽量选择两名尚未迷惑或投票影响大的玩家。"
        if phase == Phase.SHERIFF_ELECTION:
            return "本阶段只有选择自己作为 target_id/target_ids 才表示上警；skip 或 null 表示不上警。"
        if phase in {Phase.SHERIFF_VOTE, Phase.DAY_VOTE}:
            return "本阶段 target_id 表示你的投票对象；不确定也应给出最怀疑目标。"
        if phase in {Phase.DAY_SPEECH, Phase.SHERIFF_SPEECH, Phase.LAST_WORDS}:
            return "本阶段重点是 content 发言，target_id 可为空或指向你重点质疑的人。"
        return "本阶段 target_id/target_ids 必须来自合法候选。"

    def _parse_decision(self, raw: str, context: RuntimeContext) -> AgentDecision:
        cleaned = _clean_model_text(raw)
        data = _extract_json(cleaned)
        if data is None:
            if not cleaned:
                raise ValueError("LLM returned only hidden thinking and no final JSON")
            if context.phase not in {Phase.DAY_SPEECH, Phase.SHERIFF_SPEECH, Phase.LAST_WORDS}:
                raise ValueError("LLM returned non-JSON for an action phase")
            data = {"content": cleaned}

        action_type = str(data.get("action_type") or "submit")
        if action_type not in {"submit", "skip", "withdraw", "challenge", "self_destruct"}:
            action_type = "submit"
        if action_type not in (context.allowed_action_types or ["submit", "skip", "withdraw", "challenge", "self_destruct"]):
            action_type = "submit" if "submit" in (context.allowed_action_types or ["submit"]) else "skip"

        candidates = list(dict.fromkeys(context.target_candidates))
        target_id = _coerce_optional_int(data.get("target_id"))
        if target_id not in candidates:
            target_id = None

        raw_target_ids = data.get("target_ids") or []
        if not isinstance(raw_target_ids, list):
            raw_target_ids = [raw_target_ids]
        target_ids = []
        for item in raw_target_ids:
            pid = _coerce_optional_int(item)
            if pid in candidates and pid not in target_ids:
                target_ids.append(pid)

        if context.phase == Phase.SHERIFF_ELECTION:
            if target_id == context.player_id or context.player_id in target_ids:
                target_id = context.player_id
                target_ids = [context.player_id]
            else:
                action_type = "skip"
                target_id = None
                target_ids = []
        elif context.phase == Phase.CUPID_LINK:
            target_ids = _fill_targets(target_ids, candidates, 2)
        elif context.phase == Phase.FLUTIST_CHARM:
            target_ids = _fill_targets(target_ids, candidates, 2)
        elif context.phase in {Phase.SHERIFF_VOTE, Phase.DAY_VOTE, Phase.WOLF_CHAT, Phase.WOLF_BEAUTY, Phase.SEER_CHECK, Phase.WITCH_HEAL, Phase.WITCH_POISON, Phase.GUARDIAN_PROTECT, Phase.WILD_CHILD_IDOL, Phase.HUNTER_CHOICE, Phase.DEATH_SHOT, Phase.BADGE_TRANSFER}:
            if target_id is None and target_ids:
                target_id = target_ids[0]
            if target_id is None and context.phase not in {Phase.DAY_SPEECH, Phase.SHERIFF_SPEECH} and candidates:
                target_id = candidates[0]

        content = str(data.get("content") or cleaned or "过。").strip()
        content = guard_agent_text(content)
        if len(content) > 220:
            content = content[:220].rstrip() + "..."
        reason = guard_agent_text(str(data.get("reason") or "").strip(), fallback="")
        return AgentDecision(action_type=action_type, target_id=target_id, target_ids=target_ids, content=content, reason=reason, source="llm")


class OpenAIAgentsRuntime(MultiAgentRuntime):
    """OpenAI Agents SDK runtime backed by a local OpenAI-compatible vLLM endpoint."""

    def __init__(
        self,
        config: Optional[LLMRuntimeConfig] = None,
        fallback: Optional[HeuristicAgentRuntime] = None,
    ) -> None:
        super().__init__(config=config, fallback=fallback, framework="openai_agents")
        self.sdk_error = ""
        self._agent_sdk = None
        self._openai_client = None
        self._model = None
        self._sdk_disabled_until = 0.0
        self._load_sdk()

    def _load_sdk(self) -> None:
        try:
            from openai import AsyncOpenAI
            from agents import OpenAIChatCompletionsModel, set_tracing_disabled
        except Exception as exc:  # pragma: no cover - depends on optional package installation
            self.sdk_error = str(exc)
            if self.config.require_llm:
                raise RuntimeError(f"OpenAI Agents SDK requested but unavailable: {exc}") from exc
            return
        try:
            set_tracing_disabled(True)
            self._openai_client = AsyncOpenAI(base_url=self.config.base_url, api_key=self.config.api_key)
            self._model = OpenAIChatCompletionsModel(
                model=self.config.model,
                openai_client=self._openai_client,
            )
            self._agent_sdk = True
        except Exception as exc:  # pragma: no cover - SDK construction can vary by version
            self.sdk_error = str(exc)
            if self.config.require_llm:
                raise RuntimeError(f"OpenAI Agents SDK initialization failed: {exc}") from exc

    def _llm_decision(self, context: RuntimeContext) -> AgentDecision:
        if not self._agent_sdk or self._model is None:
            raise RuntimeError(f"OpenAI Agents SDK unavailable: {self.sdk_error}")
        now = time.time()
        if now < self._sdk_disabled_until:
            raise RuntimeError(self.sdk_error or "vLLM is cooling down after a failed SDK health check")
        health = self.client.health_check()
        if not health.get("ready"):
            self.sdk_error = str(health.get("error") or "vLLM /models returned no available models")
            self._sdk_disabled_until = time.time() + self.config.failure_cooldown
            raise RuntimeError(f"vLLM unavailable for OpenAI Agents SDK: {self.sdk_error}")
        try:
            from agents import Agent, ModelSettings, Runner
            from pydantic import BaseModel, ConfigDict, Field
        except Exception as exc:  # pragma: no cover
            self.sdk_error = str(exc)
            raise RuntimeError(f"OpenAI Agents SDK import failed: {exc}") from exc

        class AgentDecisionOutput(BaseModel):
            model_config = ConfigDict(extra="forbid")

            action_type: str = Field(default="submit")
            target_id: Optional[int] = None
            target_ids: list[int] = Field(default_factory=list)
            content: str = ""
            reason: str = ""

        messages = self._build_messages(context)
        system = messages[0]["content"]
        user = messages[1]["content"]
        agent = Agent(
            name=f"lyingman-player-{context.player_id}",
            instructions=system,
            model=self._model,
            model_settings=ModelSettings(
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens,
                extra_body={"chat_template_kwargs": {"enable_thinking": self.config.enable_thinking}},
            ),
            output_type=AgentDecisionOutput,
        )
        result = Runner.run_sync(agent, user, max_turns=1)
        try:
            output = result.final_output_as(AgentDecisionOutput)
            raw = output.model_dump_json()
        except Exception:
            raw = str(getattr(result, "final_output", ""))
        return self._parse_decision(raw, context)

    def decide_many(self, contexts: list[RuntimeContext], max_workers: Optional[int] = None) -> dict[int, AgentDecision]:
        return {ctx.player_id: self.decide(ctx) for ctx in contexts}

    def status(self) -> dict[str, Any]:
        status = super().status()
        ready = bool(self._agent_sdk)
        status["framework"] = "openai_agents"
        status["sdk_cooling_down"] = time.time() < self._sdk_disabled_until
        status["framework_ready"] = ready
        status["framework_error"] = self.sdk_error
        status["product_loop"]["agent_framework"] = "openai_agents"
        status["product_loop"]["framework_ready"] = ready
        status["product_loop"]["sdk"] = "openai-agents"
        if self.sdk_error:
            status["product_loop"]["framework_error"] = self.sdk_error
        return status


class LangGraphAgentRuntime(MultiAgentRuntime):
    """LangGraph-orchestrated player decisions backed by the same vLLM client."""

    def __init__(
        self,
        config: Optional[LLMRuntimeConfig] = None,
        client: Optional[OpenAICompatibleLLMClient] = None,
        fallback: Optional[HeuristicAgentRuntime] = None,
    ) -> None:
        super().__init__(config=config, client=client, fallback=fallback, framework="langgraph")
        self.graph_error = ""
        self._graph = self._compile_graph()

    def _compile_graph(self):
        try:
            from langgraph.graph import END, StateGraph
        except Exception as exc:  # pragma: no cover - depends on optional package installation
            self.graph_error = str(exc)
            if self.config.require_llm:
                raise RuntimeError(f"LangGraph requested but unavailable: {exc}") from exc
            return None

        def build_messages(state: AgentGraphState) -> AgentGraphState:
            return {"messages": self._build_messages(state["context"])}

        def call_vllm(state: AgentGraphState) -> AgentGraphState:
            return {"raw": self.client.chat(state["messages"])}

        def parse_decision(state: AgentGraphState) -> AgentGraphState:
            return {"decision": self._parse_decision(state["raw"], state["context"])}

        graph = StateGraph(AgentGraphState)
        graph.add_node("build_messages", build_messages)
        graph.add_node("call_vllm", call_vllm)
        graph.add_node("parse_decision", parse_decision)
        graph.set_entry_point("build_messages")
        graph.add_edge("build_messages", "call_vllm")
        graph.add_edge("call_vllm", "parse_decision")
        graph.add_edge("parse_decision", END)
        return graph.compile()

    def _llm_decision(self, context: RuntimeContext) -> AgentDecision:
        if self._graph is None:
            raise RuntimeError(f"LangGraph unavailable: {self.graph_error}")
        result = self._graph.invoke({"context": context})
        decision = result.get("decision")
        if not isinstance(decision, AgentDecision):
            raise RuntimeError("LangGraph did not produce a valid AgentDecision")
        return decision

    def status(self) -> dict[str, Any]:
        status = super().status()
        ready = self._graph is not None
        status["framework"] = "langgraph"
        status["framework_ready"] = ready
        status["framework_error"] = self.graph_error
        status["product_loop"]["agent_framework"] = "langgraph"
        status["product_loop"]["framework_ready"] = ready
        if self.graph_error:
            status["product_loop"]["framework_error"] = self.graph_error
        return status


def create_runtime_from_env() -> MultiAgentRuntime | HeuristicAgentRuntime:
    config = LLMRuntimeConfig.from_env()
    if config.mode == "heuristic":
        return HeuristicAgentRuntime()
    framework = (config.framework or "direct").lower()
    if framework in {"openai_agents", "openai-agent", "agents", "sdk"}:
        try:
            return OpenAIAgentsRuntime(config=config)
        except RuntimeError:
            if config.require_llm:
                raise
            return MultiAgentRuntime(config=config, framework="direct_fallback")
    if framework in {"langgraph", "lg"}:
        try:
            return LangGraphAgentRuntime(config=config)
        except RuntimeError:
            if config.require_llm:
                raise
            return MultiAgentRuntime(config=config, framework="direct_fallback")
    if framework in {"direct", "builtin", "none"}:
        return MultiAgentRuntime(config=config, framework="direct")
    if config.require_llm:
        raise RuntimeError(f"Unsupported agent framework: {config.framework}")
    return MultiAgentRuntime(config=config, framework="direct_fallback")


def _clean_model_text(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"<think>.*", "", text, flags=re.DOTALL | re.IGNORECASE)
    text = text.replace("<|im_end|>", "").strip()
    return text


def _clip_lines(lines: list[str], limit: int = 220) -> list[str]:
    return [line[:limit] for line in lines if line]


def _extract_json(text: str) -> Optional[dict[str, Any]]:
    try:
        value = json.loads(text)
        return value if isinstance(value, dict) else None
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        return None
    try:
        value = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def _coerce_optional_int(value: Any) -> Optional[int]:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _fill_targets(selected: list[int], candidates: list[int], count: int) -> list[int]:
    result = list(selected[:count])
    for pid in candidates:
        if len(result) >= count:
            break
        if pid not in result:
            result.append(pid)
    return result
