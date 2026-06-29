"""JSONL replay persistence for recorded game snapshots."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Optional


DEFAULT_REPLAY_DIR = Path(__file__).resolve().parents[1] / "replay_data"


class JsonlReplayStore:
    """Stores replay timeline records as one JSON object per line."""

    def __init__(self, directory: Optional[str | Path] = None) -> None:
        self.directory = Path(directory or os.environ.get("LYINGMAN_REPLAY_DIR") or DEFAULT_REPLAY_DIR)

    def save_record(self, game_id: str, record: dict[str, Any]) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self._path(game_id)
        state_seq = record.get("state_seq")
        if state_seq is not None and any(item.get("state_seq") == state_seq for item in self.load_records(game_id)):
            return
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")))
            handle.write("\n")

    def load_records(self, game_id: str) -> list[dict[str, Any]]:
        path = self._path(game_id)
        if not path.exists():
            return []
        records: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                records.append(json.loads(line))
        return sorted(records, key=lambda item: item.get("state_seq", 0))

    def _path(self, game_id: str) -> Path:
        safe_id = re.sub(r"[^a-zA-Z0-9_.-]", "_", game_id)
        return self.directory / f"{safe_id}.jsonl"
