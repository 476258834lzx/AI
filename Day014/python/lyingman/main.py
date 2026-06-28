"""Command line demo for the refactored Werewolf engine with multi-agent runtime."""
from __future__ import annotations

import argparse

from lyingman.agents import auto_action, create_runtime_from_env
from lyingman.engine import Phase, WerewolfGame


def run_demo(player_count: int = 8, seed: int | None = 7, max_steps: int = 300) -> dict:
    game = WerewolfGame.create(player_count, seed=seed)
    runtime = create_runtime_from_env()
    steps = 0
    while game.phase != Phase.GAME_OVER and steps < max_steps:
        action = auto_action(game, runtime)
        game.apply_action(action)
        steps += 1
    status = runtime.status() if hasattr(runtime, "status") else {"runtime": "heuristic"}
    return {"winner": game.winner, "reason": game.winner_reason, "steps": steps, "day": game.day, "runtime": status}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a Werewolf demo game with the configured multi-agent runtime.")
    parser.add_argument("--players", type=int, default=8, help="player count, 5-15")
    parser.add_argument("--seed", type=int, default=7, help="random seed for role assignment")
    parser.add_argument("--max-steps", type=int, default=300, help="maximum engine steps")
    args = parser.parse_args()
    result = run_demo(player_count=args.players, seed=args.seed, max_steps=args.max_steps)
    print(f"winner={result['winner']} day={result['day']} steps={result['steps']} reason={result['reason']}")
    print(f"runtime={result['runtime']}")


if __name__ == "__main__":
    main()
