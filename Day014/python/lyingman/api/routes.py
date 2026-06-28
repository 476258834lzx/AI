"""Optional FastAPI routes for the single-step engine."""
from __future__ import annotations

from dataclasses import asdict, is_dataclass
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field

from lyingman.agents import auto_action, create_runtime_from_env
from lyingman.engine.game import GameManager
from lyingman.engine.models import GameAction, Phase, RoleType
from .ui import UI_HTML

manager = GameManager()
runtime = create_runtime_from_env()


class CreateGameRequest(BaseModel):
    player_count: int = Field(ge=5, le=15)
    seed: Optional[int] = None
    player_names: Optional[list[str]] = None
    roles_override: Optional[list[RoleType]] = None

    model_config = ConfigDict(json_schema_extra={"examples": [{"player_count": 5, "seed": 7}]})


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


def _jsonable(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if is_dataclass(value):
        return {key: _jsonable(item) for key, item in asdict(value).items()}
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    return value


def create_router():
    try:
        from fastapi import APIRouter, HTTPException
    except Exception as exc:  # pragma: no cover - optional dependency guard
        raise RuntimeError("FastAPI is not installed. Install requirements-web.txt to enable API routes.") from exc

    router = APIRouter()

    def get_game(game_id: str):
        try:
            return manager.get_game(game_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="game not found") from exc

    @router.post("/games")
    def create_game(payload: CreateGameRequest):
        try:
            game = manager.create_game(
                payload.player_count,
                seed=payload.seed,
                player_names=payload.player_names,
                roles_override=payload.roles_override,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return game.to_snapshot()

    @router.get("/games/{game_id}")
    def read_game(game_id: str, viewer_id: Optional[int] = None):
        return get_game(game_id).to_snapshot(viewer_id)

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
        return get_game(game_id).step(_to_action(payload), viewer_id=payload.viewer_id)

    def _human_stop_reason(game, human_player_id: Optional[int]) -> Optional[str]:
        if human_player_id is None or human_player_id not in game.players:
            return None
        if not game.players[human_player_id].alive and game.phase not in {Phase.LAST_WORDS, Phase.BADGE_TRANSFER}:
            return "human_dead"
        actor_id = game.abilities.action_actor()
        if actor_id == human_player_id:
            return "waiting_for_human_action"
        if game.phase in {Phase.SHERIFF_ELECTION, Phase.SHERIFF_VOTE, Phase.DAY_VOTE}:
            return "waiting_for_human_group_action"
        return None

    @router.post("/games/{game_id}/auto-step")
    def auto_step_game(game_id: str, payload: AutoStepRequest):
        game = get_game(game_id)
        results = []
        phases = []
        stop_reason = "max_steps"
        for _ in range(payload.max_steps):
            if game.phase == Phase.GAME_OVER:
                stop_reason = "game_over"
                break
            if payload.stop_for_human:
                reason = _human_stop_reason(game, payload.human_player_id)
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
                    "snapshot": game.to_snapshot(payload.viewer_id, reveal=payload.viewer_id is None),
                }
            action.idempotency_key = f"auto-{game.state_seq}-{game.phase.value}"
            result = game.step(action, viewer_id=payload.viewer_id)
            results.append(result)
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
            "snapshot": game.to_snapshot(payload.viewer_id, reveal=payload.viewer_id is None),
        }

    @router.post("/games/{game_id}/actions")
    def submit_action(game_id: str, payload: ActionRequest):
        return get_game(game_id).step(_to_action(payload)).snapshot

    @router.get("/games/{game_id}/reveal")
    def reveal_game(game_id: str):
        return get_game(game_id).to_snapshot(reveal=True)

    @router.get("/ui", include_in_schema=False)
    def ui():
        from fastapi.responses import HTMLResponse
        return HTMLResponse(UI_HTML)

    return router

