"""Bulletproof automatic scorer for EN and TR spatial reasoning responses.

Enforces:
  - Turkish-aware Unicode normalization and case-folding (İ/i, I/ı, Ğ/ğ, Ü/ü, Ş/ş, Ö/ö, Ç/ç)
  - Anchored final-line prefix extraction (`ANSWER:` for EN, `CEVAP:` for TR)
  - Compound-first regex matching with strict word boundaries so simple directions
    (e.g. `kuzey`) NEVER match inside compound directions (e.g. `kuzeybatı`)
  - Missing, empty, unparseable, cross-language, or multi-direction outputs are
    flagged `status: "invalid"` and scored `0`, remaining in the denominator.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from pathlib import Path
from typing import Any

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.solver import DIRECTIONS, DIRECTION_EN, DIRECTION_TR

EN_TO_CODE: dict[str, str] = {v: k for k, v in DIRECTION_EN.items()}
TR_TO_CODE: dict[str, str] = {v: k for k, v in DIRECTION_TR.items()}

EN_LINE_RE = re.compile(r"^\s*(?:\*{0,2})answer(?:\*{0,2})\s*[:：]\s*(.*?)\s*$")
TR_LINE_RE = re.compile(r"^\s*(?:\*{0,2})cevap(?:\*{0,2})\s*[:：]\s*(.*?)\s*$")

# Compound directions MUST precede simple directions in both alternations.
EN_DIR_RE = re.compile(
    r"(?<!\w)(northeast|northwest|southeast|southwest|north|south|east|west)(?!\w)"
)
TR_DIR_RE = re.compile(
    r"(?<!\w)(kuzeydoğu|kuzeybatı|güneydoğu|güneybatı|kuzey|güney|doğu|batı)(?!\w)"
)


def normalize_text(text: str, language: str) -> str:
    """Normalize Unicode and apply language-appropriate case-folding.

    For Turkish (`language == "tr"`), maps `İ -> i` and `I -> ı` before
    lowercasing so dotted and dotless I/i are never conflated.
    """
    nfc = unicodedata.normalize("NFC", text)
    lang = language.lower()
    if lang == "tr":
        folded = nfc.replace("İ", "i").replace("I", "ı").lower().replace("\u0307", "")
        return unicodedata.normalize("NFC", folded)
    if lang == "en":
        return nfc.lower()
    raise ValueError(f"Unsupported language {language!r}; expected 'en' or 'tr'.")


def _extract_last_answer_payload(norm_text: str, language: str) -> str | None:
    """Return the payload of the last anchored ANSWER:/CEVAP: line, or None."""
    line_re = EN_LINE_RE if language == "en" else TR_LINE_RE
    last_payload: str | None = None
    for line in norm_text.splitlines():
        match = line_re.match(line)
        if match:
            last_payload = match.group(1)
    return last_payload


def _clean_payload(payload: str) -> str:
    """Strip surrounding markdown emphasis, backticks, quotes, and punctuation."""
    cleaned = payload.replace("*", " ").replace("`", " ").strip()
    cleaned = re.sub(r"^[\s_\"'<>]+|[\s_\"'<>.,!?;:]+$", "", cleaned)
    return cleaned


def score_response(
    raw_text: str | None,
    gold_code: str,
    language: str,
) -> dict[str, Any]:
    """Score a single raw model output against a ground-truth direction code."""
    lang = language.lower()
    if gold_code not in DIRECTIONS:
        raise ValueError(f"Invalid gold_code {gold_code!r}; expected one of {DIRECTIONS}.")
    if lang not in ("en", "tr"):
        raise ValueError(f"Invalid language {language!r}; expected 'en' or 'tr'.")

    if raw_text is None or not isinstance(raw_text, str) or not raw_text.strip():
        return {
            "status": "invalid",
            "score": 0,
            "predicted_code": None,
            "predicted_label": None,
            "gold_code": gold_code,
            "extracted_line": None,
            "invalid_reason": "empty_response",
        }

    norm = normalize_text(raw_text, lang)
    payload = _extract_last_answer_payload(norm, lang)
    if payload is None:
        return {
            "status": "invalid",
            "score": 0,
            "predicted_code": None,
            "predicted_label": None,
            "gold_code": gold_code,
            "extracted_line": None,
            "invalid_reason": "missing_answer_line",
        }

    cleaned = _clean_payload(payload)
    dir_re = EN_DIR_RE if lang == "en" else TR_DIR_RE
    label_map = EN_TO_CODE if lang == "en" else TR_TO_CODE

    matches = dir_re.findall(cleaned)
    if len(matches) == 0:
        return {
            "status": "invalid",
            "score": 0,
            "predicted_code": None,
            "predicted_label": None,
            "gold_code": gold_code,
            "extracted_line": payload,
            "invalid_reason": "no_valid_direction",
        }

    if len(matches) > 1:
        return {
            "status": "invalid",
            "score": 0,
            "predicted_code": None,
            "predicted_label": None,
            "gold_code": gold_code,
            "extracted_line": payload,
            "invalid_reason": "ambiguous_multiple_directions",
        }

    pred_label = matches[0]
    pred_code = label_map[pred_label]
    is_correct = pred_code == gold_code

    return {
        "status": "correct" if is_correct else "incorrect",
        "score": 1 if is_correct else 0,
        "predicted_code": pred_code,
        "predicted_label": pred_label,
        "gold_code": gold_code,
        "extracted_line": payload,
        "invalid_reason": None,
    }


def score_record(record: dict[str, Any]) -> dict[str, Any]:
    """Score a raw response JSONL record containing ground_truth, language, and raw_response."""
    gold_code = str(record["ground_truth"]["code"])
    language = str(record["language"])
    raw_text = record.get("raw_response")
    result = score_response(raw_text=raw_text, gold_code=gold_code, language=language)
    return {
        "case_id": record["case_id"],
        "condition": record.get("condition"),
        "language": language,
        "model": record.get("model"),
        "num_hops": record.get("num_hops"),
        "distractor_entities": record.get("distractor_entities", []),
        "raw_response": raw_text,
        **result,
    }


def score_file(jsonl_path: Path) -> dict[str, Any]:
    """Score all records in a raw response JSONL file, keeping invalid items in denominator."""
    items: list[dict[str, Any]] = []
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            record = json.loads(stripped)
            items.append(score_record(record))

    total = len(items)
    correct = sum(item["score"] for item in items)
    invalid_count = sum(1 for item in items if item["status"] == "invalid")
    incorrect_valid = sum(1 for item in items if item["status"] == "incorrect")
    accuracy_pct = (100.0 * correct / total) if total > 0 else 0.0
    invalid_pct = (100.0 * invalid_count / total) if total > 0 else 0.0

    per_label: dict[str, dict[str, Any]] = {}
    for code in DIRECTIONS:
        subset = [item for item in items if item["gold_code"] == code]
        sub_total = len(subset)
        sub_correct = sum(item["score"] for item in subset)
        sub_invalid = sum(1 for item in subset if item["status"] == "invalid")
        per_label[code] = {
            "correct": sub_correct,
            "total": sub_total,
            "invalid": sub_invalid,
            "accuracy_pct": (100.0 * sub_correct / sub_total) if sub_total > 0 else 0.0,
        }

    return {
        "file": str(jsonl_path),
        "total": total,
        "correct": correct,
        "incorrect_valid": incorrect_valid,
        "invalid_count": invalid_count,
        "accuracy_pct": accuracy_pct,
        "invalid_pct": invalid_pct,
        "per_label": per_label,
        "items": items,
    }


def main() -> None:
    """CLI entry point to score one or more raw response JSONL files."""
    parser = argparse.ArgumentParser(description="Score raw LLM response JSONL files.")
    parser.add_argument("files", nargs="+", type=Path, help="Paths to raw response JSONL files.")
    args = parser.parse_args()

    for path in args.files:
        summary = score_file(path)
        print(
            f"{path.name}: {summary['correct']}/{summary['total']} "
            f"({summary['accuracy_pct']:.2f}%) | invalid={summary['invalid_count']}"
        )


if __name__ == "__main__":
    main()
