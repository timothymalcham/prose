"""External public-dataset loaders for empirical calibration & validation.

Allows running prose_engine benchmarks against standard open-access datasets
(e.g., CLEAR readability corpus CSV, JSONL/CSV grammar or authorship corpora)
in addition to the built-in self-contained benchmark datasets.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class ReadabilityItem:
    item_id: str
    text: str
    target_difficulty: float  # Higher = harder / more complex
    label: str = ""


@dataclass
class AuthorshipItem:
    item_id: str
    author: str
    topic: str
    text: str


def load_clear_readability_csv(
    csv_path: str | Path,
    *,
    text_column: str = "Excerpt",
    score_column: str = "BT_easiness",
    invert_easiness: bool = True,
    limit: int | None = None,
) -> list[ReadabilityItem]:
    """Load passages from the CommonLit Ease of Readability (CLEAR) CSV corpus.

    In CLEAR, `BT_easiness` is higher for easier texts; by default
    `invert_easiness=True` negates it so `target_difficulty` rises with difficulty.
    """
    path = Path(csv_path)
    items: list[ReadabilityItem] = []
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for idx, row in enumerate(reader):
            if limit is not None and len(items) >= limit:
                break
            text = (row.get(text_column) or "").strip()
            raw_score = row.get(score_column)
            if not text or raw_score in (None, ""):
                continue
            try:
                val = float(raw_score)
            except ValueError:
                continue
            diff = -val if invert_easiness else val
            item_id = str(row.get("ID") or row.get("id") or f"clear_{idx}")
            label = str(row.get("Category") or row.get("Genre") or "")
            items.append(ReadabilityItem(item_id=item_id, text=text, target_difficulty=diff, label=label))
    return items


def find_shared_datasets_dir() -> Path | None:
    """Locate the monorepo's shared `benchmarks/datasets` directory when present."""
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "benchmarks" / "datasets"
        if candidate.is_dir():
            return candidate
    return None


def load_shared_json_dataset(filename: str) -> list[dict]:
    """Load a canonical cross-language JSON fixture from `benchmarks/datasets/`."""
    ds_dir = find_shared_datasets_dir()
    if ds_dir is None:
        raise FileNotFoundError("Could not locate shared benchmarks/datasets directory.")
    target = ds_dir / filename
    return json.loads(target.read_text(encoding="utf-8"))


def load_authorship_jsonl(jsonl_path: str | Path) -> list[AuthorshipItem]:
    """Load external authorship benchmark records from JSONL.

    Expected keys per line: `author`, `topic`, `text`, optional `id`.
    """
    path = Path(jsonl_path)
    items: list[AuthorshipItem] = []
    with path.open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            items.append(
                AuthorshipItem(
                    item_id=str(row.get("id") or f"auth_{idx}"),
                    author=str(row["author"]),
                    topic=str(row.get("topic") or "unknown"),
                    text=str(row["text"]),
                )
            )
    return items
