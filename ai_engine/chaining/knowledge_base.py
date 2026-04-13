from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List


def load_rules(rules_path: str | Path | None = None) -> List[Dict[str, Any]]:
    if rules_path is None:
        rules_path = Path(__file__).resolve().parent / "rules.json"
    with Path(rules_path).open("r", encoding="utf-8") as f:
        return json.load(f)


def load_diseases(diseases_path: str | Path | None = None) -> List[Dict[str, Any]]:
    if diseases_path is None:
        diseases_path = Path(__file__).resolve().parents[2] / "data" / "diseases.json"
    with Path(diseases_path).open("r", encoding="utf-8") as f:
        return json.load(f)
