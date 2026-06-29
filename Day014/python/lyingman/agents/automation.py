"""Automation helpers that let multiple player agents drive a game.

This file is the bridge between the deterministic Python rule engine and the
multi-agent decision layer.  It never bypasses validation: every output becomes a
``GameAction`` and is still checked by ``WerewolfGame.step``.
"""
from __future__ import annotations

from typing import Protocol

from lyingman.engine.game import WerewolfGame
from lyingman.engine.models import GameAction, GameSnapshot, Phase
from .runtime import AgentDecision, RuntimeContext


class DecisionRuntime(Protocol):
    def decide(self, context: RuntimeContext): ...


def decide_many(runtime: DecisionRuntime, contexts: list[RuntimeContext]):
    if hasattr(runtime, "decide_many"):
        return runtime.decide_many(contexts)
    return {ctx.player_id: runtime.decide(ctx) for ctx in contexts}




def _decision_summary(actor_id: int, decision: AgentDecision) -> dict[str, object]:
    return decision.summary(actor_id)


def _group_decision_summary(decisions: dict[int, AgentDecision]) -> list[dict[str, object]]:
    return [_decision_summary(actor_id, decisions[actor_id]) for actor_id in sorted(decisions)]

def build_context(game: WerewolfGame, player_id: int, target_candidates: list[int] | None = None) -> RuntimeContext:
    snapshot = game.to_snapshot(player_id)
    candidates = list(snapshot.target_candidates if target_candidates is None else target_candidates)
    player = game.players[player_id]
    return RuntimeContext(
        player_id=player_id,
        game_id=game.game_id,
        player_name=player.name,
        role=player.role,
        phase=game.phase,
        day=game.day,
        public_state=_players_summary(snapshot),
        private_message=snapshot.private_message,
        target_candidates=candidates,
        wolf_chat_history=[f"{record.player_id}号建议刀{record.proposed_target_id}: {record.content}" for record in snapshot.wolf_chat_records[-8:]],
        players_summary=_players_summary(snapshot),
        recent_speeches=[f"D{speech.day} {speech.player_id}号[{speech.speech_type}]: {speech.content}" for speech in snapshot.speeches[-12:]],
        recent_events=[f"D{event.day} {event.phase}: {event.message}" for event in snapshot.events[-12:]],
        votes_summary=_votes_summary(snapshot),
        allowed_action_types=snapshot.available_actions,
    )


def auto_action(game: WerewolfGame, runtime: DecisionRuntime) -> GameAction:
    phase = game.phase
    if phase == Phase.SHERIFF_ELECTION:
        return _sheriff_election_action(game, runtime)
    if phase == Phase.SHERIFF_VOTE:
        return _vote_action(game, runtime, sheriff=True)
    if phase == Phase.DAY_VOTE:
        return _vote_action(game, runtime, sheriff=False)

    actor_id = game.abilities.action_actor()
    if actor_id is None:
        return GameAction(None, "skip")
    if phase == Phase.WOLF_CHAT and game.night.wolf_cursor == 0:
        _prepare_wolf_chat_decisions(game, runtime)
    cached = getattr(game, "_agent_cached_actions", {})
    cache_key = (game.day, game.phase.value, actor_id)
    if cache_key in cached:
        return cached.pop(cache_key)
    context = build_context(game, actor_id)
    decision = runtime.decide(context)
    return decision.to_action(actor_id)


def _sheriff_election_action(game: WerewolfGame, runtime: DecisionRuntime) -> GameAction:
    candidate_ids: list[int] = []
    contexts = [build_context(game, player.id, target_candidates=[player.id]) for player in game.alive_players()]
    decisions = decide_many(runtime, contexts)
    for player in game.alive_players():
        decision = decisions[player.id]
        if decision.action_type != "skip" and (decision.target_id == player.id or player.id in decision.target_ids):
            candidate_ids.append(player.id)
    if not candidate_ids:
        fallback = _preferred_sheriff_candidates(game)
        candidate_ids = fallback[:1]
    return GameAction(None, "submit", target_ids=list(dict.fromkeys(candidate_ids)), extra={"agent_decisions": _group_decision_summary(decisions)})


def _vote_action(game: WerewolfGame, runtime: DecisionRuntime, sheriff: bool) -> GameAction:
    votes: dict[int, int] = {}
    contexts: list[RuntimeContext] = []
    candidate_map: dict[int, list[int]] = {}
    for player in game.alive_players():
        if not player.can_vote:
            continue
        if sheriff and player.id in game.sheriff_on_stage_ids:
            continue
        candidates = list(game.sheriff_candidate_ids) if sheriff else [p.id for p in game.alive_players() if p.id != player.id]
        if not candidates:
            continue
        candidate_map[player.id] = candidates
        contexts.append(build_context(game, player.id, target_candidates=candidates))
    decisions = decide_many(runtime, contexts)
    for voter_id, candidates in candidate_map.items():
        decision = decisions[voter_id]
        target = decision.target_id if decision.target_id in candidates else None
        if target is None and decision.target_ids:
            target = next((pid for pid in decision.target_ids if pid in candidates), None)
        if target is None:
            target = candidates[0]
        votes[voter_id] = target
    return GameAction(None, "submit", votes=votes, extra={"agent_decisions": _group_decision_summary(decisions)})


def _prepare_wolf_chat_decisions(game: WerewolfGame, runtime: DecisionRuntime) -> None:
    actor_ids = list(game.night.wolf_actor_ids)
    if not actor_ids:
        return
    cached = getattr(game, "_agent_cached_actions", None)
    if cached is None:
        cached = {}
        setattr(game, "_agent_cached_actions", cached)

    first_contexts = [build_context(game, actor_id) for actor_id in actor_ids]
    first_decisions = decide_many(runtime, first_contexts)
    proposals = [
        f"{actor_id}号初提案刀{first_decisions[actor_id].target_id}: {first_decisions[actor_id].content}"
        for actor_id in actor_ids
    ]
    final_contexts = []
    for actor_id in actor_ids:
        ctx = build_context(game, actor_id)
        ctx.wolf_chat_history = list(ctx.wolf_chat_history) + proposals
        final_contexts.append(ctx)
    final_decisions = decide_many(runtime, final_contexts)
    for actor_id in actor_ids:
        cached[(game.day, Phase.WOLF_CHAT.value, actor_id)] = final_decisions[actor_id].to_action(actor_id)


def _preferred_sheriff_candidates(game: WerewolfGame) -> list[int]:
    alive = [p.id for p in game.alive_players()]
    if not alive:
        return []
    offset = (game.rng_seed or game.day or 0) % len(alive)
    return alive[offset:] + alive[:offset]


def _players_summary(snapshot: GameSnapshot) -> str:
    rows = []
    for view in snapshot.players:
        status = "存活" if view.alive else "死亡"
        role = view.role or "身份未知"
        sheriff = " 警长" if view.is_sheriff else ""
        vote = "可投票" if view.can_vote else "无票"
        rows.append(f"{view.id}号 {view.name} {status}{sheriff} {vote} {role}")
    return "\n".join(rows)


def _votes_summary(snapshot: GameSnapshot) -> str:
    if not snapshot.votes:
        return "无"
    return "\n".join(
        f"D{vote.day} {vote.voter_id}号 -> {vote.target_id}号 权重{vote.weight} [{vote.vote_type}]"
        for vote in snapshot.votes[-16:]
    )
