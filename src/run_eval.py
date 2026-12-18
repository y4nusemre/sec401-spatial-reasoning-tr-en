"""Deterministic evaluation runner for Ollama and OpenAI-compatible LLM APIs.

Logs exact run metadata to results/run_config.json and saves every complete,
unedited raw model response to results/raw_responses/<model>_<condition>.jsonl.
Supports --dry-run (verifies dataset + prompt rendering without API calls or
fabricating outputs) and --cot (optional Chain-of-Thought coordinate-table mode).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.scorer import score_response

DEFAULT_CONDITIONS: tuple[str, ...] = ("en_standard", "tr_standard", "tr_distractor")
SEED: int = 42
TEMPERATURE: float = 0.0
TOP_P: float = 1.0


def slugify_model(model_name: str) -> str:
    """Convert a model identifier into a filesystem-safe slug."""
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", model_name.strip())
    return slug.strip("_") or "model"


def load_prompts(prompts_path: Path) -> dict[str, Any]:
    """Load frozen prompt templates from prompts/prompts.json."""
    return json.loads(prompts_path.read_text(encoding="utf-8"))


def load_condition_records(data_dir: Path, split: str, condition: str) -> list[dict[str, Any]]:
    """Load JSONL records for a dataset split and condition."""
    path = data_dir / split / f"{condition}.jsonl"
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset condition file not found: {path}. Run `python3 -m src.generate_dataset` first."
        )
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                records.append(json.loads(stripped))
    return records


def select_prompt_template(
    prompts_doc: dict[str, Any],
    condition: str,
    cot: bool,
) -> tuple[str, dict[str, str]]:
    """Resolve the prompt template key and dictionary for a condition and CoT flag."""
    templates = prompts_doc["templates"]
    if cot:
        key = "en_cot" if condition == "en_standard" else "tr_cot"
    else:
        key = condition
    if key not in templates:
        raise KeyError(f"Prompt template {key!r} not found in prompts.json.")
    return key, templates[key]


def render_messages(
    template: dict[str, str],
    record: dict[str, Any],
) -> tuple[str, str]:
    """Render system and user prompt strings for a single evaluation record."""
    system_prompt = template["system"]
    user_prompt = template["user"].format(
        context=record["context"],
        question=record["question"],
    )
    return system_prompt, user_prompt


def call_model_api(
    provider: str,
    base_url: str,
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int,
    timeout_sec: int,
    max_retries: int = 5,
) -> tuple[str, dict[str, Any]]:
    """Call Ollama or OpenAI-compatible chat endpoint with deterministic decoding."""
    clean_base = base_url.rstrip("/")
    prov = provider.lower().strip()

    if prov == "ollama":
        url = f"{clean_base}/api/chat"
        headers = {"Content-Type": "application/json"}
        payload: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "options": {
                "temperature": TEMPERATURE,
                "top_p": TOP_P,
                "num_predict": max_tokens,
                "seed": SEED,
            },
        }
    elif prov in ("openai_compatible", "openai"):
        url = f"{clean_base}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": TEMPERATURE,
            "top_p": TOP_P,
            "max_tokens": max_tokens,
        }
        # Google's OpenAI-compatible endpoint rejects the optional `seed` field.
        if "generativelanguage.googleapis.com" not in clean_base:
            payload["seed"] = SEED
    else:
        raise ValueError(
            f"Unsupported PROVIDER {provider!r}; expected 'ollama' or 'openai_compatible'."
        )

    last_error: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=timeout_sec)
            if resp.status_code == 400 and "seed" in payload and "seed" in resp.text.lower():
                payload.pop("seed", None)
                continue
            if resp.status_code in (429, 500, 502, 503, 504):
                raise requests.HTTPError(
                    f"Transient HTTP {resp.status_code}: {resp.text[:300]}",
                    response=resp,
                )
            resp.raise_for_status()
            data = resp.json()

            if prov == "ollama":
                content = data["message"]["content"]
                usage = {
                    "prompt_tokens": data.get("prompt_eval_count"),
                    "completion_tokens": data.get("eval_count"),
                }
            else:
                content = data["choices"][0]["message"]["content"]
                usage = data.get("usage", {})

            return str(content), usage
        except (requests.RequestException, KeyError, IndexError, ValueError) as exc:
            last_error = exc
            if attempt < max_retries:
                is_rate_limit = isinstance(exc, requests.HTTPError) and exc.response is not None and exc.response.status_code == 429
                backoff = (5 * (2**attempt)) if is_rate_limit else (2**attempt)
                time.sleep(min(backoff, 60))
            else:
                break

    raise RuntimeError(f"API call failed after {max_retries + 1} attempts: {last_error}")


def _load_existing_case_ids(output_path: Path) -> set[str]:
    """Read case_ids already recorded in an output JSONL file for --resume."""
    if not output_path.exists():
        return set()
    done: set[str] = set()
    with output_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            if row.get("case_id"):
                done.add(str(row["case_id"]))
    return done


def _resolve_runtime_config(args: argparse.Namespace) -> dict[str, Any]:
    """Resolve provider, endpoint, models, and decoding settings from .env and CLI."""
    load_dotenv()
    provider = (getattr(args, "provider", None) or os.getenv("PROVIDER", "ollama")).strip()
    if getattr(args, "base_url", None):
        base_url = args.base_url.strip()
    elif provider.lower() == "ollama" and getattr(args, "provider", None):
        base_url = "http://localhost:11434"
    else:
        base_url = os.getenv("API_BASE_URL", "http://localhost:11434").strip()
    api_key = os.getenv("API_KEY", "").strip()
    max_tokens = int(getattr(args, "max_tokens", None) or os.getenv("MAX_TOKENS", "512"))
    timeout_sec = int(os.getenv("TIMEOUT_SEC", "120"))
    delay_sec = float(getattr(args, "delay", 0.0) or 0.0)

    if args.models:
        models = list(args.models)
    else:
        model_tr = os.getenv("MODEL_TR", "trendyol-llm-8b").strip()
        model_multi = os.getenv("MODEL_MULTI", "qwen2.5:7b").strip()
        models = [model_tr]
        if model_multi and model_multi != model_tr:
            models.append(model_multi)

    return {
        "provider": provider,
        "api_base_url": base_url,
        "api_key": api_key,
        "models": models,
        "max_tokens": max_tokens,
        "timeout_sec": timeout_sec,
        "delay_sec": delay_sec,
    }


def run_evaluation(args: argparse.Namespace, project_root: Path | None = None) -> dict[str, Any]:
    """Execute evaluation (or dry-run validation) across models and conditions."""
    root = project_root or Path(__file__).resolve().parent.parent
    cfg = _resolve_runtime_config(args)
    prompts_doc = load_prompts(root / "prompts" / "prompts.json")
    manifest_path = root / "data" / args.split / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    templates_used: dict[str, Any] = {}
    condition_data: dict[str, list[dict[str, Any]]] = {}
    for cond in args.conditions:
        records = load_condition_records(root / "data", args.split, cond)
        tmpl_key, tmpl = select_prompt_template(prompts_doc, cond, args.cot)
        templates_used[cond] = {"template_key": tmpl_key, **tmpl}
        condition_data[cond] = records

    if args.dry_run:
        # Verify prompt rendering and scorer wiring in memory without touching results/
        rendered_count = 0
        for model in cfg["models"]:
            for cond, records in condition_data.items():
                tmpl = templates_used[cond]
                for rec in records:
                    sys_p, usr_p = render_messages(tmpl, rec)
                    assert sys_p and usr_p
                    # Verify scorer contract using canonical gold word (in-memory only)
                    gold_word = rec["ground_truth"][rec["language"]]
                    prefix = "ANSWER:" if rec["language"] == "en" else "CEVAP:"
                    check = score_response(f"{prefix} {gold_word}", rec["ground_truth"]["code"], rec["language"])
                    assert check["status"] == "correct"
                    rendered_count += 1

        summary = {
            "mode": "dry_run",
            "split": args.split,
            "cot": args.cot,
            "provider": cfg["provider"],
            "api_base_url": cfg["api_base_url"],
            "models": cfg["models"],
            "conditions": list(args.conditions),
            "prompts_rendered": rendered_count,
            "prompt_version": prompts_doc["version"],
            "manifest_files": manifest["files"],
        }
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return summary

    if cfg["provider"].lower() in ("openai_compatible", "openai") and not cfg["api_key"]:
        raise RuntimeError(
            "PROVIDER is openai_compatible but API_KEY is empty. Set API_KEY in .env before running."
        )

    results_dir = root / "results"
    raw_dir = results_dir / ("pilot_responses" if args.split == "pilot" else "raw_responses")
    raw_dir.mkdir(parents=True, exist_ok=True)

    run_timestamp = datetime.now(timezone.utc).isoformat()
    run_entry = {
        "timestamp_utc": run_timestamp,
        "split": args.split,
        "conditions": list(args.conditions),
        "cot": args.cot,
        "provider": cfg["provider"],
        "api_base_url": cfg["api_base_url"],
        "models": [
            {"model": m, "slug": slugify_model(m)} for m in cfg["models"]
        ],
        "decoding": {
            "temperature": TEMPERATURE,
            "top_p": TOP_P,
            "max_tokens": cfg["max_tokens"],
            "seed": SEED if "generativelanguage.googleapis.com" not in cfg["api_base_url"] else None,
        },
        "prompt_version": prompts_doc["version"],
        "prompts_used": templates_used,
        "dataset_manifest": manifest,
    }
    config_path = results_dir / "run_config.json"
    existing_runs: list[dict[str, Any]] = []
    if config_path.exists():
        prev = json.loads(config_path.read_text(encoding="utf-8"))
        if isinstance(prev.get("runs"), list):
            existing_runs = prev["runs"]
        elif prev:
            existing_runs = [prev]
    existing_runs.append(run_entry)
    run_config = {**run_entry, "runs": existing_runs}
    config_path.write_text(
        json.dumps(run_config, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    completed_files: list[str] = []
    for model in cfg["models"]:
        model_slug = slugify_model(model)
        for cond in args.conditions:
            suffix = "_cot" if args.cot else ""
            out_path = raw_dir / f"{model_slug}_{cond}{suffix}.jsonl"
            existing_ids = _load_existing_case_ids(out_path) if args.resume else set()
            mode = "a" if args.resume and out_path.exists() else "w"
            tmpl = templates_used[cond]
            records = condition_data[cond]

            with out_path.open(mode, encoding="utf-8") as fh:
                for idx, rec in enumerate(records, start=1):
                    case_id = rec["case_id"]
                    if case_id in existing_ids:
                        continue

                    sys_p, usr_p = render_messages(tmpl, rec)
                    t0 = time.monotonic()
                    error_msg: str | None = None
                    raw_text = ""
                    usage: dict[str, Any] = {}
                    try:
                        raw_text, usage = call_model_api(
                            provider=cfg["provider"],
                            base_url=cfg["api_base_url"],
                            api_key=cfg["api_key"],
                            model=model,
                            system_prompt=sys_p,
                            user_prompt=usr_p,
                            max_tokens=cfg["max_tokens"],
                            timeout_sec=cfg["timeout_sec"],
                        )
                    except Exception as exc:  # noqa: BLE001
                        error_msg = str(exc)

                    elapsed = round(time.monotonic() - t0, 3)
                    out_row = {
                        "case_id": case_id,
                        "split": rec["split"],
                        "condition": cond,
                        "cot": args.cot,
                        "language": rec["language"],
                        "model": model,
                        "model_slug": model_slug,
                        "num_hops": rec["num_hops"],
                        "query_pair": rec["query_pair"],
                        "distractor_entities": rec.get("distractor_entities", []),
                        "ground_truth": rec["ground_truth"],
                        "system_prompt": sys_p,
                        "user_prompt": usr_p,
                        "raw_response": raw_text,
                        "usage": usage,
                        "latency_sec": elapsed,
                        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                        "error": error_msg,
                    }
                    fh.write(json.dumps(out_row, ensure_ascii=False) + "\n")
                    fh.flush()
                    print(
                        f"[{model_slug} | {cond}{suffix}] {idx}/{len(records)} {case_id} "
                        f"({elapsed:.2f}s){' ERROR' if error_msg else ''}",
                        flush=True,
                    )
                    if cfg["delay_sec"] > 0 and idx < len(records):
                        time.sleep(cfg["delay_sec"])

            completed_files.append(str(out_path))

    return {"mode": "live", "files": completed_files, "run_config": str(results_dir / "run_config.json")}


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for run_eval.py."""
    parser = argparse.ArgumentParser(
        description="Run deterministic TR/EN 2D spatial reasoning evaluation."
    )
    parser.add_argument(
        "--split",
        choices=("pilot", "full"),
        default="pilot",
        help="Dataset split to evaluate (default: pilot).",
    )
    parser.add_argument(
        "--conditions",
        nargs="+",
        choices=DEFAULT_CONDITIONS,
        default=list(DEFAULT_CONDITIONS),
        help="Conditions to run (default: en_standard tr_standard tr_distractor).",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Explicit model names overriding MODEL_TR / MODEL_MULTI in .env.",
    )
    parser.add_argument(
        "--provider",
        choices=("ollama", "openai_compatible"),
        default=None,
        help="Override PROVIDER from .env.",
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help="Override API_BASE_URL from .env.",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Override MAX_TOKENS from .env.",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.0,
        help="Optional delay in seconds between consecutive API calls.",
    )
    parser.add_argument(
        "--cot",
        action="store_true",
        help="Use Chain-of-Thought coordinate-table prompts (en_cot / tr_cot).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from existing JSONL outputs by skipping completed case_ids.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate dataset, prompts, and scorer wiring without calling any API or writing results.",
    )
    return parser


def main() -> None:
    """CLI entry point."""
    parser = build_arg_parser()
    args = parser.parse_args()
    run_evaluation(args)


if __name__ == "__main__":
    main()
