"""Deterministic matched TR/EN 2D multi-hop spatial dataset generator.

Generates:
  - data/pilot/: 8 balanced base cases (1 per compass direction)
  - data/full/:  64 balanced base cases (8 per compass direction)

Each base case is solved purely by src.solver.solve_case (deterministic geometry),
then rendered into matched JSONL condition files:
  - en_standard.jsonl
  - tr_standard.jsonl
  - tr_distractor.jsonl
"""

from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Any

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.solver import (
    DIRECTIONS,
    DIRECTION_EN,
    DIRECTION_VECTORS,
    compute_direction,
    solve_case,
    verify_dataset,
)

SEED: int = 42

ENTITY_POOL: tuple[str, ...] = (
    "Ali",
    "Ayşe",
    "Can",
    "Deniz",
    "Ece",
    "Kaan",
    "Mert",
    "Zeynep",
    "Bora",
    "Elif",
    "Okan",
    "Seda",
)

TURKISH_GENITIVE: dict[str, str] = {
    "Ali": "Ali'nin",
    "Ayşe": "Ayşe'nin",
    "Can": "Can'ın",
    "Deniz": "Deniz'in",
    "Ece": "Ece'nin",
    "Kaan": "Kaan'ın",
    "Mert": "Mert'in",
    "Zeynep": "Zeynep'in",
    "Bora": "Bora'nın",
    "Elif": "Elif'in",
    "Okan": "Okan'ın",
    "Seda": "Seda'nın",
}

TURKISH_PREDICATE: dict[str, str] = {
    "N": "kuzeyindedir",
    "S": "güneyindedir",
    "E": "doğusundadır",
    "W": "batısındadır",
    "NE": "kuzeydoğusundadır",
    "NW": "kuzeybatısındadır",
    "SE": "güneydoğusundadır",
    "SW": "güneybatısındadır",
}


def render_statement_en(edge: dict[str, Any]) -> str:
    """Render a single relation edge in natural English."""
    dist = int(edge["distance"])
    unit_word = "unit" if dist == 1 else "units"
    dir_en = DIRECTION_EN[edge["direction"]]
    return f"{edge['subject']} is {dist} {unit_word} {dir_en} of {edge['reference']}."


def render_statement_tr(edge: dict[str, Any]) -> str:
    """Render a single relation edge in natural Turkish with exact semantic parity."""
    dist = int(edge["distance"])
    ref_gen = TURKISH_GENITIVE[edge["reference"]]
    pred_tr = TURKISH_PREDICATE[edge["direction"]]
    return f"{edge['subject']}, {ref_gen} {dist} birim {pred_tr}."


def render_question_en(target: str, reference: str) -> str:
    """Render the query question in English."""
    return f"What direction is {target} from {reference}?"


def render_question_tr(target: str, reference: str) -> str:
    """Render the query question in Turkish."""
    return f"{target}, {TURKISH_GENITIVE[reference]} hangi yönündedir?"


def _find_valid_step_sequence(
    target_dir: str,
    num_hops: int,
    rng: random.Random,
    used_signatures: set[tuple[str, ...]],
) -> tuple[list[str], dict[int, tuple[int, int]]]:
    """Sample a non-overlapping 3-to-5 hop step sequence ending strictly along target_dir."""
    max_attempts = 25000
    for _ in range(max_attempts):
        steps = [rng.choice(DIRECTIONS) for _ in range(num_hops)]
        # Require at least 2 distinct step directions to avoid trivial repetition
        if len(set(steps)) < 2:
            continue

        sig = tuple(steps)
        if sig in used_signatures:
            continue

        x, y = 0, 0
        visited: set[tuple[int, int]] = {(0, 0)}
        coords: dict[int, tuple[int, int]] = {0: (0, 0)}
        overlap = False
        for idx, d in enumerate(steps, start=1):
            vx, vy = DIRECTION_VECTORS[d]
            x += vx
            y += vy
            if (x, y) in visited:
                overlap = True
                break
            visited.add((x, y))
            coords[idx] = (x, y)

        if overlap or (x, y) == (0, 0):
            continue

        try:
            computed = compute_direction(x, y)
        except ValueError:
            continue

        if computed == target_dir:
            used_signatures.add(sig)
            return steps, coords

    raise RuntimeError(
        f"Failed to sample a valid {num_hops}-hop path for direction {target_dir} "
        f"after {max_attempts} attempts."
    )


def _build_base_case(
    case_id: str,
    split: str,
    target_dir: str,
    num_hops: int,
    rng: random.Random,
    used_signatures: set[tuple[str, ...]],
) -> dict[str, Any]:
    """Construct and solver-verify a single base case with 2 disjoint distractors."""
    steps, node_coords = _find_valid_step_sequence(
        target_dir=target_dir,
        num_hops=num_hops,
        rng=rng,
        used_signatures=used_signatures,
    )

    # Sample num_hops + 1 main entities and 3 disjoint distractor entities
    needed_main = num_hops + 1
    chosen = rng.sample(ENTITY_POOL, needed_main + 3)
    main_entities = chosen[:needed_main]
    dist_entities = chosen[needed_main:]

    coordinates = {
        main_entities[idx]: [xy[0], xy[1]] for idx, xy in node_coords.items()
    }

    relation_chain: list[dict[str, Any]] = []
    for idx, step_dir in enumerate(steps):
        relation_chain.append(
            {
                "subject": main_entities[idx + 1],
                "reference": main_entities[idx],
                "direction": step_dir,
                "distance": 1,
            }
        )

    # Build 2 irrelevant distractor relations involving 3 unrelated entities
    d_a, d_b, d_c = dist_entities
    d1_dir = rng.choice(DIRECTIONS)
    d2_dir = rng.choice([d for d in DIRECTIONS if d != d1_dir])
    distractors = [
        {
            "subject": d_b,
            "reference": d_a,
            "direction": d1_dir,
            "distance": 1,
        },
        {
            "subject": d_c,
            "reference": d_b,
            "direction": d2_dir,
            "distance": 1,
        },
    ]

    # Deterministic interleaved positions for the 2 distractors while preserving
    # the exact relative order of the main relation_chain statements.
    total_with_dist = len(relation_chain) + len(distractors)
    dist_positions = sorted(rng.sample(range(total_with_dist), len(distractors)))

    query_pair = [main_entities[-1], main_entities[0]]
    case: dict[str, Any] = {
        "case_id": case_id,
        "split": split,
        "num_hops": num_hops,
        "entities": main_entities,
        "coordinates": coordinates,
        "relation_chain": relation_chain,
        "query_pair": query_pair,
        "distractors": distractors,
        "distractor_entities": dist_entities,
        "distractor_positions": dist_positions,
    }

    solved = solve_case(case)
    case["ground_truth"] = {
        "code": solved["code"],
        "en": solved["en"],
        "tr": solved["tr"],
        "dx": solved["dx"],
        "dy": solved["dy"],
    }
    return case


def _render_condition_records(
    cases: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    """Render base cases into en_standard, tr_standard, and tr_distractor records."""
    en_records: list[dict[str, Any]] = []
    tr_records: list[dict[str, Any]] = []
    tr_dist_records: list[dict[str, Any]] = []

    for case in cases:
        chain = case["relation_chain"]
        target, reference = case["query_pair"]

        en_lines = [render_statement_en(edge) for edge in chain]
        tr_lines = [render_statement_tr(edge) for edge in chain]

        dist_lines = [render_statement_tr(edge) for edge in case["distractors"]]
        dist_positions = set(case["distractor_positions"])
        combined_tr_lines: list[str] = []
        main_iter = iter(tr_lines)
        dist_iter = iter(dist_lines)
        total_len = len(tr_lines) + len(dist_lines)
        for idx in range(total_len):
            if idx in dist_positions:
                combined_tr_lines.append(next(dist_iter))
            else:
                combined_tr_lines.append(next(main_iter))

        shared = {
            "case_id": case["case_id"],
            "split": case["split"],
            "num_hops": case["num_hops"],
            "query_pair": case["query_pair"],
            "ground_truth": case["ground_truth"],
        }

        en_records.append(
            {
                **shared,
                "condition": "en_standard",
                "language": "en",
                "context": " ".join(en_lines),
                "question": render_question_en(target, reference),
                "distractor_entities": [],
            }
        )
        tr_records.append(
            {
                **shared,
                "condition": "tr_standard",
                "language": "tr",
                "context": " ".join(tr_lines),
                "question": render_question_tr(target, reference),
                "distractor_entities": [],
            }
        )
        tr_dist_records.append(
            {
                **shared,
                "condition": "tr_distractor",
                "language": "tr",
                "context": " ".join(combined_tr_lines),
                "question": render_question_tr(target, reference),
                "distractor_entities": case["distractor_entities"],
            }
        )

    return {
        "en_standard": en_records,
        "tr_standard": tr_records,
        "tr_distractor": tr_dist_records,
    }


def _sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_split(
    split_dir: Path,
    cases: list[dict[str, Any]],
    expected_per_direction: int,
    seed_used: int,
) -> dict[str, Any]:
    """Verify, serialize, and return manifest metadata for a dataset split."""
    split_dir.mkdir(parents=True, exist_ok=True)
    verification = verify_dataset(cases, expected_per_direction=expected_per_direction)

    base_path = split_dir / "base_cases.json"
    base_path.write_text(json.dumps(cases, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    rendered = _render_condition_records(cases)
    condition_files: dict[str, str] = {}
    for cond_name, records in rendered.items():
        out_path = split_dir / f"{cond_name}.jsonl"
        with out_path.open("w", encoding="utf-8") as fh:
            for rec in records:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        condition_files[cond_name] = _sha256_file(out_path)

    manifest = {
        "split": split_dir.name,
        "seed": seed_used,
        "verification": verification,
        "files": {
            "base_cases.json": _sha256_file(base_path),
            **{f"{k}.jsonl": v for k, v in condition_files.items()},
        },
    }
    manifest_path = split_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def generate_all(project_root: Path | None = None) -> dict[str, Any]:
    """Generate both pilot (8 cases) and full (64 cases) verified datasets."""
    root = project_root or Path(__file__).resolve().parent.parent
    used_signatures: set[tuple[str, ...]] = set()

    # 1. Pilot split: 8 cases (1 per direction), varied 3/4/5 hops
    pilot_rng = random.Random(SEED)
    pilot_hops = [3, 4, 5, 3, 4, 5, 3, 4]
    pilot_cases: list[dict[str, Any]] = []
    for idx, (direction, hops) in enumerate(zip(DIRECTIONS, pilot_hops), start=1):
        pilot_cases.append(
            _build_base_case(
                case_id=f"pilot_{idx:03d}",
                split="pilot",
                target_dir=direction,
                num_hops=hops,
                rng=pilot_rng,
                used_signatures=used_signatures,
            )
        )

    # 2. Full split: 64 cases (8 per direction: 3x 3-hop, 3x 4-hop, 2x 5-hop)
    full_rng = random.Random(SEED + 1000)
    per_dir_hops = [3, 3, 3, 4, 4, 4, 5, 5]
    raw_full_specs: list[tuple[str, int]] = []
    for direction in DIRECTIONS:
        for hops in per_dir_hops:
            raw_full_specs.append((direction, hops))
    full_rng.shuffle(raw_full_specs)

    full_cases: list[dict[str, Any]] = []
    for idx, (direction, hops) in enumerate(raw_full_specs, start=1):
        full_cases.append(
            _build_base_case(
                case_id=f"full_{idx:03d}",
                split="full",
                target_dir=direction,
                num_hops=hops,
                rng=full_rng,
                used_signatures=used_signatures,
            )
        )

    pilot_manifest = _write_split(root / "data" / "pilot", pilot_cases, expected_per_direction=1, seed_used=SEED)
    full_manifest = _write_split(root / "data" / "full", full_cases, expected_per_direction=8, seed_used=SEED + 1000)

    return {"pilot": pilot_manifest, "full": full_manifest}


def main() -> None:
    """CLI entry point for dataset generation."""
    manifests = generate_all()
    for split_name, manifest in manifests.items():
        v = manifest["verification"]
        print(
            f"[{split_name}] total={v['total_cases']} "
            f"labels={v['label_counts']} hops={v['hop_counts']} verified={v['verified']}"
        )


if __name__ == "__main__":
    main()
