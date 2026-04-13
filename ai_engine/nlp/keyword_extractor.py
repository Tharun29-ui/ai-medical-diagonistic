from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Set

from ai_engine.nlp.preprocess import preprocess_text


class SymptomKeywordExtractor:
    def __init__(self, synonyms_path: str | Path | None = None):
        if synonyms_path is None:
            synonyms_path = Path(__file__).resolve().parent / "symptom_synonyms.json"
        with Path(synonyms_path).open("r", encoding="utf-8") as f:
            self.synonyms: Dict[str, str] = json.load(f)

    def extract(self, text: str) -> List[str]:
        lowered = text.lower()
        extracted: Set[str] = set()

        for phrase, canonical in self.synonyms.items():
            if phrase in lowered:
                extracted.add(canonical)

        processed_tokens = preprocess_text(text)
        for token in processed_tokens:
            if token in self.synonyms:
                extracted.add(self.synonyms[token])
            elif token in self.synonyms.values():
                extracted.add(token)

        return sorted(extracted)


if __name__ == "__main__":
    text = "I have high temperature, body pain and throwing up since yesterday"
    print(SymptomKeywordExtractor().extract(text))
