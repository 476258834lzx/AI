"""Optional FastAPI routes for the single-step engine."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, is_dataclass
from enum import Enum
import time
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field

from lyingman.agents import auto_action, create_runtime_from_env
from lyingman.agents.personas import persona_for_player
from lyingman.engine.game import GameManager
from lyingman.engine.models import GameAction, Phase, RoleType, StepResult
from lyingman.replay import JsonlReplayStore
from .ui import UI_HTML

manager = GameManager()
runtime = create_runtime_from_env()
replay_store = JsonlReplayStore()


@dataclass(slots=True)
class GameSession:
    game_id: str
    mode: str = "play"
    human_player_id: Optional[int] = None
    created_at: float = field(default_factory=time.time)
    timeline: list[dict[str, Any]] = field(default_factory=list)


sessions: dict[str, GameSession] = {}


class CreateGameRequest(BaseModel):
    player_count: int = Field(ge=5, le=15)
    seed: Optional[int] = None
    player_names: Optional[list[str]] = None
    roles_override: Optional[list[RoleType]] = None
    mode: str = "play"
    human_player_id: Optional[int] = None

    model_config = ConfigDict(json_schema_extra={"examples": [{"player_count": 5, "seed": 7, "mode": "play", "human_player_id": 0}]})


class ActionRequest(BaseModel):
    actor_id: Optional[int] = None
    action_type: str = "submit"
    target_id: Optional[int] = None
    target_ids: list[int] = Field(default_factory=list)
    content: str = ""
    votes: dict[int, int] = Field(default_factory=dict)
    extra: dict[str, object] = Field(default_factory=dict)
    idempotency_key: Optional[str] = None
    client_seq: Optional[int] = None


class StepRequest(ActionRequest):
    viewer_id: Optional[int] = None


class AutoStepRequest(BaseModel):
    viewer_id: Optional[int] = None
    human_player_id: Optional[int] = None
    max_steps: int = Field(default=1, ge=1, le=80)
    stop_for_human: bool = True
    fill_missing_public_actions: bool = True


def _jsonable(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if is_dataclass(value):
        return {key: _jsonable(item) for key, item in asdict(value).items()}
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    if isinstance(value, tuple):
        return [_jsonable(item) for item in value]
    if isinstance(value, set):
        return sorted(_jsonable(item) for item in value)
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    return value


def _normalize_mode(mode: str) -> str:
    lowered = (mode or "play").lower()
    if lowered in {"play", "player", "human"}:
        return "play"
    if lowered in {"spectator", "watch", "observer"}:
        return "spectator"
    raise ValueError("mode must be 'play' or 'spectator'")




def _attach_personas(data: Any) -> Any:
    if not isinstance(data, dict):
        return data
    players = data.get("players")
    if isinstance(players, list):
        for player in players:
            if not isinstance(player, dict):
                continue
            try:
                player_id = int(player.get("id"))
            except (TypeError, ValueError):
                continue
            player.setdefault("persona", persona_for_player(player_id).to_public_dict())
    return data

def _snapshot_response(snapshot: Any, session: GameSession, viewer_id: Optional[int] = None, view: Optional[str] = None) -> dict[str, Any]:
    data = _attach_personas(_jsonable(snapshot))
    data["mode"] = session.mode
    data["human_player_id"] = session.human_player_id
    data["viewer_id"] = viewer_id
    data["view"] = view or ("player" if viewer_id is not None else "public")
    data["created_at"] = session.created_at
    data["replay_available"] = bool(session.timeline or replay_store.load_records(session.game_id))
    return data


def _agent_decision_summary(action: Optional[GameAction]) -> Optional[Any]:
    if action is None:
        return None
    summary = action.extra.get("agent_decision") or action.extra.get("agent_decisions")
    return _jsonable(summary) if summary else None


def _record_replay(session: GameSession, game, action: Optional[GameAction] = None, result: Optional[StepResult] = None) -> None:
    if any(item["state_seq"] == game.state_seq for item in session.timeline):
        return
    result_summary = None
    if result is not None:
        result_summary = {
            "accepted": result.accepted,
            "error": result.error,
            "server_seq": result.server_seq,
            "effects": list(result.effects),
        }
    record = {
        "state_seq": game.state_seq,
        "day": game.day,
        "phase": game.phase.value,
        "winner": game.winner,
        "winner_reason": game.winner_reason,
        "action": _jsonable(action) if action is not None else None,
        "agent_decision": _agent_decision_summary(action),
        "result": result_summary,
        "public": _attach_personas(_jsonable(game.to_snapshot(None, reveal=False))),
        "god": _attach_personas(_jsonable(game.to_snapshot(reveal=True))),
        "players": {str(player_id): _attach_personas(_jsonable(game.to_snapshot(player_id))) for player_id in game.players},
    }
    session.timeline.append(record)
    replay_store.save_record(session.game_id, record)


def _ensure_timeline_loaded(session: GameSession) -> None:
    if session.timeline:
        return
    session.timeline.extend(replay_store.load_records(session.game_id))


def _timeline_summary(session: GameSession) -> list[dict[str, Any]]:
    return [
        {
            "state_seq": item["state_seq"],
            "day": item["day"],
            "phase": item["phase"],
            "winner": item["winner"],
            "winner_reason": item["winner_reason"],
            "action_type": item["action"].get("action_type") if item.get("action") else None,
            "accepted": item["result"].get("accepted") if item.get("result") else True,
        }
        for item in session.timeline
    ]


def _replay_index(session: GameSession) -> list[dict[str, Any]]:
    rows = []
    for item in session.timeline:
        action = item.get("action") or {}
        result = item.get("result") or {}
        agent_decision = item.get("agent_decision")
        rows.append(
            {
                "state_seq": item["state_seq"],
                "day": item["day"],
                "phase": item["phase"],
                "winner": item["winner"],
                "winner_reason": item["winner_reason"],
                "action": {
                    "actor_id": action.get("actor_id"),
                    "action_type": action.get("action_type"),
                    "target_id": action.get("target_id"),
                    "target_ids": action.get("target_ids") or [],
                    "content": action.get("content") or "",
                    "votes": action.get("votes") or {},
                } if action else None,
                "result": {
                    "accepted": result.get("accepted", True),
                    "error": result.get("error"),
                    "effects": result.get("effects") or [],
                },
                "agent_decision": agent_decision,
                "views": {
                    "public": f"/games/{session.game_id}/replay/{item['state_seq']}?view=public",
                    "god": f"/games/{session.game_id}/replay/{item['state_seq']}?view=god",
                    "players": [int(player_id) for player_id in item.get("players", {})],
                },
            }
        )
    return rows


def _replay_snapshot(session: GameSession, state_seq: int, viewer_id: Optional[int], reveal: bool = False, view: Optional[str] = None) -> dict[str, Any]:
    record = next((item for item in session.timeline if item["state_seq"] == state_seq), None)
    if record is None:
        raise KeyError(state_seq)
    normalized_view = (view or "").lower()
    actual_viewer_id = viewer_id
    actual_view = "player" if viewer_id is not None else "public"
    if reveal or normalized_view == "god":
        snapshot = record["god"]
        actual_viewer_id = None
        actual_view = "god"
    elif viewer_id is None or normalized_view == "public":
        snapshot = record["public"]
        actual_viewer_id = None
        actual_view = "public"
    else:
        snapshot = record["players"].get(str(viewer_id))
        if snapshot is None:
            raise KeyError(viewer_id)
    return _snapshot_response(snapshot, session, viewer_id=actual_viewer_id, view=actual_view)


def _step_response(result: StepResult, session: GameSession, viewer_id: Optional[int] = None) -> dict[str, Any]:
    data = _jsonable(result)
    data["snapshot"] = _snapshot_response(result.snapshot, session, viewer_id=viewer_id)
    return data


def create_router():
    try:
        from fastapi import APIRouter, HTTPException
    except Exception as exc:  # pragma: no cover - optional dependency guard
        raise RuntimeError("FastAPI is not installed. Install the project web extra to enable API routes.") from exc

    router = APIRouter()

    def get_game(game_id: str):
        try:
            return manager.get_game(game_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="game not found") from exc

    def get_session(game_id: str) -> GameSession:
        if game_id not in sessions:
            get_game(game_id)
            sessions[game_id] = GameSession(game_id=game_id)
        return sessions[game_id]

    def live_play_locked(session: GameSession, game) -> bool:
        return session.mode == "play" and game.phase != Phase.GAME_OVER

    def live_play_viewer_id(session: GameSession, game, requested_viewer_id: Optional[int], reveal: bool = False) -> Optional[int]:
        if not live_play_locked(session, game):
            return requested_viewer_id
        if reveal:
            raise HTTPException(status_code=403, detail="Reveal/replay views are available after game over in play mode.")
        return session.human_player_id

    def ensure_replay_view_allowed(session: GameSession, game, viewer_id: Optional[int], reveal: bool = False, view: Optional[str] = None) -> Optional[int]:
        if not live_play_locked(session, game):
            return viewer_id
        normalized_view = (view or "").lower()
        if reveal or normalized_view == "god" or (viewer_id is not None and viewer_id != session.human_player_id):
            raise HTTPException(status_code=403, detail="Replay views are available after game over in play mode.")
        return session.human_player_id

    def ensure_human_step_allowed(session: GameSession, game, action: GameAction, viewer_id: Optional[int] = None) -> Optional[int]:
        if not live_play_locked(session, game):
            return viewer_id
        human_player_id = session.human_player_id
        if human_player_id is None:
            raise HTTPException(status_code=403, detail="play mode requires a human player")
        if viewer_id is not None and viewer_id != human_player_id:
            raise HTTPException(status_code=403, detail="play mode actions must use the human player view")
        if game.phase in {Phase.SHERIFF_ELECTION, Phase.SHERIFF_VOTE, Phase.DAY_VOTE}:
            if action.actor_id is not None and action.actor_id != human_player_id:
                raise HTTPException(status_code=403, detail="play mode can only submit the human player's public action")
            vote_actor_ids = {int(actor_id) for actor_id in action.votes}
            if vote_actor_ids - {human_player_id}:
                raise HTTPException(status_code=403, detail="play mode can only submit the human player's vote")
            return human_player_id
        if action.actor_id != human_player_id:
            raise HTTPException(status_code=403, detail="play mode can only submit the human player's action")
        return human_player_id

    @router.get("/health")
    def health():
        status = runtime.status() if hasattr(runtime, "status") else {"runtime": "heuristic"}
        return {
            "ok": True,
            "api": "fastapi",
            "engine": "ready",
            "games": len(sessions),
            "runtime": status,
            "vllm_ready": bool(status.get("product_loop", {}).get("vllm_ready")),
            "replay_store": {"backend": "jsonl", "directory": str(replay_store.directory)},
        }

    @router.post("/games")
    def create_game(payload: CreateGameRequest):
        try:
            mode = _normalize_mode(payload.mode)
            human_player_id = payload.human_player_id
            if mode == "play" and human_player_id is None:
                human_player_id = 0
            if human_player_id is not None and not 0 <= human_player_id < payload.player_count:
                raise ValueError("human_player_id must be a valid player id")
            game = manager.create_game(
                payload.player_count,
                seed=payload.seed,
                player_names=payload.player_names,
                roles_override=payload.roles_override,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        session = GameSession(
            game_id=game.game_id,
            mode=mode,
            human_player_id=human_player_id if mode == "play" else None,
        )
        sessions[game.game_id] = session
        _record_replay(session, game)
        viewer_id = session.human_player_id if mode == "play" else None
        return _snapshot_response(game.to_snapshot(viewer_id), session, viewer_id=viewer_id)

    @router.get("/games/{game_id}")
    def read_game(game_id: str, viewer_id: Optional[int] = None, reveal: bool = False, seq: Optional[int] = None, view: Optional[str] = None):
        game = get_game(game_id)
        session = get_session(game_id)
        if seq is not None:
            try:
                effective_viewer_id = ensure_replay_view_allowed(session, game, viewer_id=viewer_id, reveal=reveal, view=view)
                return _replay_snapshot(session, seq, viewer_id=effective_viewer_id, reveal=reveal, view=view)
            except KeyError as exc:
                raise HTTPException(status_code=404, detail="replay snapshot not found") from exc
        effective_viewer_id = live_play_viewer_id(session, game, viewer_id, reveal=reveal)
        return _snapshot_response(game.to_snapshot(effective_viewer_id, reveal=reveal), session, viewer_id=effective_viewer_id, view="god" if reveal else None)

    def _to_action(payload: ActionRequest) -> GameAction:
        return GameAction(
            actor_id=payload.actor_id,
            action_type=payload.action_type,
            target_id=payload.target_id,
            target_ids=payload.target_ids,
            content=payload.content,
            votes=payload.votes,
            extra=payload.extra,
            idempotency_key=payload.idempotency_key,
            client_seq=payload.client_seq,
        )

    def _auto_action(game) -> GameAction:
        return auto_action(game, runtime)

    @router.get("/agent-runtime")
    def agent_runtime_status():
        status = runtime.status() if hasattr(runtime, "status") else {"runtime": "heuristic"}
        return status

    @router.post("/games/{game_id}/step")
    def step_game(game_id: str, payload: StepRequest):
        game = get_game(game_id)
        session = get_session(game_id)
        action = _to_action(payload)
        effective_viewer_id = ensure_human_step_allowed(session, game, action, viewer_id=payload.viewer_id)
        result = game.step(action, viewer_id=effective_viewer_id)
        if result.accepted:
            _record_replay(session, game, action=action, result=result)
        return _step_response(result, session, viewer_id=effective_viewer_id)

    def _human_stop_reason(game, human_player_id: Optional[int]) -> Optional[str]:
        if human_player_id is None or human_player_id not in game.players:
            return None
        if not game.players[human_player_id].alive and game.phase not in {Phase.LAST_WORDS, Phase.BADGE_TRANSFER, Phase.DEATH_SHOT}:
            return "human_dead"
        actor_id = game.abilities.action_actor()
        if actor_id == human_player_id:
            return "waiting_for_human_action"
        if game.phase in {Phase.SHERIFF_ELECTION, Phase.SHERIFF_VOTE, Phase.DAY_VOTE}:
            status = game._public_action_status()
            if status is None or human_player_id in status.pending_actor_ids:
                return "waiting_for_human_group_action"
        return None

    @router.post("/games/{game_id}/auto-step")
    def auto_step_game(game_id: str, payload: AutoStepRequest):
        game = get_game(game_id)
        session = get_session(game_id)
        human_player_id = session.human_player_id if session.mode == "play" else payload.human_player_id
        viewer_id = session.human_player_id if live_play_locked(session, game) else payload.viewer_id
        results = []
        phases = []
        stop_reason = "max_steps"
        for _ in range(payload.max_steps):
            if game.phase == Phase.GAME_OVER:
                stop_reason = "game_over"
                break
            if payload.stop_for_human:
                reason = _human_stop_reason(game, human_player_id)
                if reason:
                    stop_reason = reason
                    break
            phases.append(game.phase.value)
            try:
                action = _auto_action(game)
            except RuntimeError as exc:
                stop_reason = "llm_unavailable"
                return {
                    "steps": len(results),
                    "stop_reason": stop_reason,
                    "error": str(exc),
                    "phases": phases,
                    "results": results,
                    "runtime": runtime.status() if hasattr(runtime, "status") else {"runtime": "heuristic"},
                    "snapshot": _snapshot_response(game.to_snapshot(viewer_id, reveal=viewer_id is None), session, viewer_id=viewer_id),
                }
            action.idempotency_key = f"auto-{game.state_seq}-{game.phase.value}"
            result = game.step(action, viewer_id=viewer_id)
            if result.accepted:
                _record_replay(session, game, action=action, result=result)
            results.append(_step_response(result, session, viewer_id=viewer_id))
            if not result.accepted:
                stop_reason = "action_rejected"
                break
        else:
            if game.phase == Phase.GAME_OVER:
                stop_reason = "game_over"
        return {
            "steps": len(results),
            "stop_reason": stop_reason,
            "phases": phases,
            "results": results,
            "runtime": runtime.status() if hasattr(runtime, "status") else {"runtime": "heuristic"},
            "snapshot": _snapshot_response(game.to_snapshot(viewer_id, reveal=viewer_id is None), session, viewer_id=viewer_id),
        }

    @router.post("/games/{game_id}/actions")
    def submit_action(game_id: str, payload: ActionRequest):
        game = get_game(game_id)
        session = get_session(game_id)
        action = _to_action(payload)
        effective_viewer_id = ensure_human_step_allowed(session, game, action)
        result = game.step(action, viewer_id=effective_viewer_id)
        if result.accepted:
            _record_replay(session, game, action=action, result=result)
        return _snapshot_response(result.snapshot, session, viewer_id=effective_viewer_id)

    @router.get("/games/{game_id}/reveal")
    def reveal_game(game_id: str):
        game = get_game(game_id)
        session = get_session(game_id)
        if live_play_locked(session, game):
            raise HTTPException(status_code=403, detail="Reveal/replay views are available after game over in play mode.")
        return _snapshot_response(game.to_snapshot(reveal=True), session, view="god")

    @router.get("/games/{game_id}/timeline")
    def timeline(game_id: str):
        session = get_session(game_id)
        _ensure_timeline_loaded(session)
        return {"game_id": game_id, "mode": session.mode, "human_player_id": session.human_player_id, "timeline": _timeline_summary(session)}

    @router.get("/games/{game_id}/replay")
    def replay_index(game_id: str):
        session = get_session(game_id)
        _ensure_timeline_loaded(session)
        return {
            "game_id": game_id,
            "mode": session.mode,
            "human_player_id": session.human_player_id,
            "created_at": session.created_at,
            "timeline": _replay_index(session),
        }

    @router.get("/games/{game_id}/replay/{state_seq}")
    def replay_snapshot(game_id: str, state_seq: int, viewer_id: Optional[int] = None, reveal: bool = False, view: Optional[str] = None):
        game = get_game(game_id)
        session = get_session(game_id)
        try:
            _ensure_timeline_loaded(session)
            effective_viewer_id = ensure_replay_view_allowed(session, game, viewer_id=viewer_id, reveal=reveal, view=view)
            return _replay_snapshot(session, state_seq, viewer_id=effective_viewer_id, reveal=reveal, view=view)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="replay snapshot not found") from exc

    @router.get("/ui", include_in_schema=False)
    def ui():
        from fastapi.responses import HTMLResponse
        return HTMLResponse(UI_HTML)

    return router
