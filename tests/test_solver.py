"""Unit and dataset-integrity tests for src/solver.py and generated splits."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.generate_dataset import generate_all
from src.solver import (
    DIRECTIONS,
    DIRECTION_VECTORS,
    compute_direction,
    reconstruct_coordinates,
    solve_case,
    verify_dataset,
)


@pytest.mark.parametrize("code,vec", list(DIRECTION_VECTORS.items()))
def test_compute_direction_all_eight_at_unit_and_scaled_distances(
    code: str, vec: tuple[int, int]
) -> None:
    assert compute_direction(vec[0], vec[1]) == code
    assert compute_direction(vec[0] * 3, vec[1] * 3) == code


@pytest.mark.parametrize(
    "dx,dy",
    [(0, 0), (1, 2), (-2, 1), (3, -1), (-4, -2), (True, 1), (0, False)],
)
def test_compute_direction_rejects_ambiguous_or_invalid_displacements(
    dx: int, dy: int
) -> None:
    with pytest.raises(ValueError):
        compute_direction(dx, dy)


def test_reconstruct_coordinates_ignores_stored_and_detects_contradiction() -> None:
    consistent_chain = [
        {"subject": "B", "reference": "A", "direction": "N", "distance": 1},
        {"subject": "C", "reference": "B", "direction": "E", "distance": 1},
    ]
    coords = reconstruct_coordinates(consistent_chain, root_entity="A")
    assert coords == {"A": (0, 0), "B": (0, 1), "C": (1, 1)}

    contradictory_chain = [
        {"subject": "B", "reference": "A", "direction": "N", "distance": 1},
        {"subject": "C", "reference": "B", "direction": "E", "distance": 1},
        {"subject": "C", "reference": "A", "direction": "N", "distance": 1},
    ]
    with pytest.raises(ValueError, match="contradiction"):
        reconstruct_coordinates(contradictory_chain, root_entity="A")


def test_solve_case_translation_invariant_and_detects_stored_mismatch() -> None:
    case = {
        "case_id": "t_001",
        "entities": ["Ali", "Ayşe", "Can", "Deniz"],
        "coordinates": {
            "Ali": [10, 10],
            "Ayşe": [10, 11],
            "Can": [11, 11],
            "Deniz": [11, 12],
        },
        "relation_chain": [
            {"subject": "Ayşe", "reference": "Ali", "direction": "N", "distance": 1},
            {"subject": "Can", "reference": "Ayşe", "direction": "E", "distance": 1},
            {"subject": "Deniz", "reference": "Can", "direction": "N", "distance": 1},
        ],
        "query_pair": ["Deniz", "Ali"],
        "distractors": [
            {"subject": "Mert", "reference": "Kaan", "direction": "W", "distance": 1},
            {"subject": "Ece", "reference": "Mert", "direction": "S", "distance": 1},
        ],
    }
    # (dx, dy) = (1, 2) is non-45-degree -> must fail strict alignment!
    with pytest.raises(ValueError, match="Ambiguous"):
        solve_case(case)

    # Fix Deniz to go E once more -> (dx, dy) = (2, 2) -> NE
    case["relation_chain"][2]["direction"] = "E"
    case["coordinates"]["Deniz"] = [12, 11]
    # Now (dx, dy) = (2, 1) still ambiguous; make step 3 NE from Can? (1,1)+(1,1)=(2,2) -> NE!
    case["relation_chain"][2]["direction"] = "NE"
    case["coordinates"]["Deniz"] = [12, 12]

    solved = solve_case(case)
    assert solved["code"] == "NE"
    assert solved["en"] == "northeast"
    assert solved["tr"] == "kuzeydoğu"
    assert (solved["dx"], solved["dy"]) == (2, 2)

    # Corrupt stored coordinates -> solver must reject mismatch
    case["coordinates"]["Deniz"] = [99, 99]
    with pytest.raises(ValueError, match="Stored coordinate mismatch"):
        solve_case(case)


def test_solve_case_rejects_overlapping_distractor_entities() -> None:
    case = {
        "case_id": "t_002",
        "entities": ["Ali", "Ayşe", "Can", "Deniz"],
        "relation_chain": [
            {"subject": "Ayşe", "reference": "Ali", "direction": "N", "distance": 1},
            {"subject": "Can", "reference": "Ayşe", "direction": "E", "distance": 1},
            {"subject": "Deniz", "reference": "Can", "direction": "S", "distance": 1},
        ],
        "query_pair": ["Deniz", "Ali"],
        "distractors": [
            {"subject": "Mert", "reference": "Ali", "direction": "W", "distance": 1},
        ],
    }
    with pytest.raises(ValueError, match="disjoint"):
        solve_case(case)


def test_generated_pilot_and_full_datasets_balanced_and_matched(tmp_path: Path) -> None:
    manifests = generate_all(project_root=tmp_path)

    assert manifests["pilot"]["verification"]["total_cases"] == 8
    assert manifests["pilot"]["verification"]["label_counts"] == {d: 1 for d in DIRECTIONS}

    assert manifests["full"]["verification"]["total_cases"] == 64
    assert manifests["full"]["verification"]["label_counts"] == {d: 8 for d in DIRECTIONS}

    for split, expected_total, expected_per_dir in (("pilot", 8, 1), ("full", 64, 8)):
        split_dir = tmp_path / "data" / split
        base_cases = json.loads((split_dir / "base_cases.json").read_text(encoding="utf-8"))
        summary = verify_dataset(base_cases, expected_per_direction=expected_per_dir)
        assert summary["total_cases"] == expected_total

        en_rows = [json.loads(line) for line in (split_dir / "en_standard.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        tr_rows = [json.loads(line) for line in (split_dir / "tr_standard.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        dist_rows = [json.loads(line) for line in (split_dir / "tr_distractor.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]

        assert len(en_rows) == len(tr_rows) == len(dist_rows) == expected_total
        for en_r, tr_r, di_r in zip(en_rows, tr_rows, dist_rows):
            assert en_r["case_id"] == tr_r["case_id"] == di_r["case_id"]
            assert en_r["ground_truth"] == tr_r["ground_truth"] == di_r["ground_truth"]
            assert en_r["query_pair"] == tr_r["query_pair"] == di_r["query_pair"]
            assert en_r["num_hops"] == tr_r["num_hops"] == di_r["num_hops"]
            assert len(di_r["distractor_entities"]) == 3
            for ent in di_r["distractor_entities"]:
                assert ent in di_r["context"]
                assert ent not in tr_r["context"]
