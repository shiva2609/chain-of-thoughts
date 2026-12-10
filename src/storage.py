"""Append-only JSONL results store with checkpoint/resume key indexing."""

import hashlib
import json
from pathlib import Path
from typing import Any, Optional


def make_prompt_hash(prompt: str) -> str:
    """Return SHA-1 hex digest of a prompt string."""
    return hashlib.sha1(prompt.encode("utf-8")).hexdigest()


def make_record_key(
    model: str,
    task: str,
    item_id: str,
    condition: str,
    param: Optional[dict[str, Any]] = None,
) -> tuple[str, str, str, str, str]:
    """Canonical deduplication key for checkpoint/resume."""
    param_str = json.dumps(param or {}, sort_keys=True)
    return (model, task, item_id, condition, param_str)


class JSONLStore:
    """Append-only JSONL store supporting fast resume checks."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._seen: set[tuple[str, str, str, str, str]] = set()
        if self.path.exists():
            self._load_index()

    def _load_index(self) -> None:
        with self.path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                key = make_record_key(
                    rec["model"],
                    rec["task"],
                    rec["item_id"],
                    rec["condition"],
                    rec.get("param"),
                )
                self._seen.add(key)

    def has(
        self,
        model: str,
        task: str,
        item_id: str,
        condition: str,
        param: Optional[dict[str, Any]] = None,
    ) -> bool:
        return make_record_key(model, task, item_id, condition, param) in self._seen

    def append(self, record: dict[str, Any]) -> None:
        key = make_record_key(
            record["model"],
            record["task"],
            record["item_id"],
            record["condition"],
            record.get("param"),
        )
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._seen.add(key)

    def read_all(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        records: list[dict[str, Any]] = []
        with self.path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        return records
