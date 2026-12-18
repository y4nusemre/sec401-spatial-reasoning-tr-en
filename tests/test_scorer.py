"""Unit tests for src/scorer.py and sandboxed E2E test for src/analyze.py."""

from __future__ import annotations

import json
import unicodedata
from pathlib import Path

import pytest

from src.analyze import analyze_results
from src.scorer import normalize_text, score_file, score_response


@pytest.mark.parametrize(
    "raw_ans,gold,expected_status,expected_pred",
    [
        ("CEVAP: kuzeybatı", "N", "incorrect", "NW"),
        ("CEVAP: kuzeydoğu", "N", "incorrect", "NE"),
        ("CEVAP: güneybatı", "S", "incorrect", "SW"),
        ("CEVAP: güneydoğu", "S", "incorrect", "SE"),
        ("CEVAP: kuzeybatı", "W", "incorrect", "NW"),
        ("CEVAP: güneydoğu", "E", "incorrect", "SE"),
        ("CEVAP: kuzeybatı", "NW", "correct", "NW"),
    ],
)
def test_turkish_compound_substring_guard(
    raw_ans: str, gold: str, expected_status: str, expected_pred: str
) -> None:
    res = score_response(raw_ans, gold_code=gold, language="tr")
    assert res["status"] == expected_status
    assert res["predicted_code"] == expected_pred
    assert res["score"] == (1 if expected_status == "correct" else 0)


@pytest.mark.parametrize(
    "raw_ans,gold,expected_status,expected_pred",
    [
        ("ANSWER: northwest", "N", "incorrect", "NW"),
        ("ANSWER: northeast", "E", "incorrect", "NE"),
        ("ANSWER: southwest", "W", "incorrect", "SW"),
        ("ANSWER: southeast", "S", "incorrect", "SE"),
        ("ANSWER: northwest", "NW", "correct", "NW"),
    ],
)
def test_english_compound_substring_guard(
    raw_ans: str, gold: str, expected_status: str, expected_pred: str
) -> None:
    res = score_response(raw_ans, gold_code=gold, language="en")
    assert res["status"] == expected_status
    assert res["predicted_code"] == expected_pred


def test_turkish_unicode_case_folding_and_nfd() -> None:
    assert normalize_text("İSTANBUL IĞDIR ŞĞÜÖÇ", "tr") == "istanbul ığdır şğüöç"

    for raw, gold, expected_code in (
        ("CEVAP: KUZEYBATI", "NW", "NW"),
        ("CEVAP: GÜNEYDOĞU", "SE", "SE"),
        ("CEVAP: DOĞU", "E", "E"),
        ("CEVAP: BATI", "W", "W"),
        ("CEVAP: **Kuzeydoğu**.", "NE", "NE"),
        # NFD decomposed uppercase Turkish
        (unicodedata.normalize("NFD", "CEVAP: GÜNEYDOĞU"), "SE", "SE"),
    ):
        res = score_response(raw, gold_code=gold, language="tr")
        assert res["status"] == "correct"
        assert res["predicted_code"] == expected_code
        assert res["score"] == 1


@pytest.mark.parametrize(
    "raw_ans,lang",
    [
        ("", "tr"),
        ("   \n  ", "en"),
        (None, "tr"),
        ("Sonuç kuzeybatı yönündedir.", "tr"),
        ("The target is north of reference.", "en"),
        ("CEVAP: kuzey veya batı", "tr"),
        ("CEVAP: kuzeybatı / kuzey", "tr"),
        ("ANSWER: north west", "en"),
        ("ANSWER: north or south", "en"),
        ("CEVAP: merkez", "tr"),
        ("CEVAP: kuzeybatısı", "tr"),
        ("ANSWER: north", "tr"),
        ("CEVAP: north", "tr"),
        ("CEVAP: kuzey", "en"),
    ],
)
def test_invalid_empty_ambiguous_and_cross_lang_score_zero(
    raw_ans: str | None, lang: str
) -> None:
    res = score_response(raw_ans, gold_code="NW", language=lang)
    assert res["status"] == "invalid"
    assert res["score"] == 0
    assert res["predicted_code"] is None


def test_last_answer_line_is_used_and_invalid_stays_in_denominator(tmp_path: Path) -> None:
    records = [
        {
            "case_id": "c1",
            "condition": "tr_standard",
            "language": "tr",
            "model": "test-model",
            "ground_truth": {"code": "NW"},
            "raw_response": "Adım 1...\nCEVAP: kuzeybatı",
        },
        {
            "case_id": "c2",
            "condition": "tr_standard",
            "language": "tr",
            "model": "test-model",
            "ground_truth": {"code": "N"},
            "raw_response": "CEVAP: kuzeybatı",
        },
        {
            "case_id": "c3",
            "condition": "tr_standard",
            "language": "tr",
            "model": "test-model",
            "ground_truth": {"code": "E"},
            "raw_response": "CEVAP: doğu ya da batı",
        },
        {
            "case_id": "c4",
            "condition": "tr_standard",
            "language": "tr",
            "model": "test-model",
            "ground_truth": {"code": "S"},
            "raw_response": "",
        },
    ]
    jsonl_path = tmp_path / "test_tr_standard.jsonl"
    jsonl_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
        encoding="utf-8",
    )

    summary = score_file(jsonl_path)
    assert summary["total"] == 4
    assert summary["correct"] == 1
    assert summary["incorrect_valid"] == 1
    assert summary["invalid_count"] == 2
    assert summary["accuracy_pct"] == pytest.approx(25.0)
    assert summary["invalid_pct"] == pytest.approx(50.0)


def test_analyze_pipeline_end_to_end_sandboxed(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw_responses"
    out_dir = tmp_path / "results"
    fig_dir = tmp_path / "figures"
    raw_dir.mkdir(parents=True)

    # 8 balanced cases covering all 8 directions, exercising every error cluster
    cases = [
        ("pilot_001", "N", "ANSWER: north", "CEVAP: kuzey", "CEVAP: kuzey"),
        ("pilot_002", "S", "ANSWER: south", "CEVAP: kuzey", "CEVAP: kuzey"),          # axis_inversion in TR
        ("pilot_003", "E", "ANSWER: east", "CEVAP: doğu", "CEVAP: batı"),            # distractor_confusion (flipped from TR)
        ("pilot_004", "W", "ANSWER: northwest", "CEVAP: batı", "CEVAP: batı"),       # diagonal_drop in EN, I->C in EN->TR
        ("pilot_005", "NE", "ANSWER: northeast", "CEVAP: kuzey", "CEVAP: kuzey"),    # diagonal_drop in TR
        ("pilot_006", "NW", "ANSWER: east", "CEVAP: güneybatı", "CEVAP: doğu"),      # multi_hop_drift in EN
        ("pilot_007", "SE", "missing prefix", "CEVAP: güneydoğu", "CEVAP: ",),       # invalid_format in EN & TR_DIST
        ("pilot_008", "SW", "ANSWER: southwest", "CEVAP: güneybatı", "Bora güneyde.\nCEVAP: kuzey"),  # distractor_confusion
    ]

    cond_specs = [
        ("en_standard", "en", 2),
        ("tr_standard", "tr", 3),
        ("tr_distractor", "tr", 4),
    ]
    for cond, lang, idx in cond_specs:
        rows = []
        for cid, gold, en_resp, tr_resp, dist_resp in cases:
            resp = {2: en_resp, 3: tr_resp, 4: dist_resp}[idx]
            rows.append(
                {
                    "case_id": cid,
                    "condition": cond,
                    "language": lang,
                    "model": "demo/model",
                    "num_hops": 3,
                    "distractor_entities": ["Bora", "Elif", "Seda"] if cond == "tr_distractor" else [],
                    "ground_truth": {"code": gold},
                    "raw_response": resp,
                }
            )
        (raw_dir / f"demo_model_{cond}.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
            encoding="utf-8",
        )

    summary = analyze_results(raw_dir=raw_dir, output_dir=out_dir, figures_dir=fig_dir)
    assert summary is not None

    en_vs_tr = summary["paired_transitions"]["demo_model"]["en_vs_tr"]
    assert en_vs_tr["c_to_i"]["case_ids"] == ["pilot_002", "pilot_005"]
    assert en_vs_tr["i_to_c"]["case_ids"] == ["pilot_004", "pilot_007"]

    tr_vs_dist = summary["paired_transitions"]["demo_model"]["tr_vs_tr_distractor"]
    assert tr_vs_dist["c_to_i"]["case_ids"] == ["pilot_003", "pilot_007", "pilot_008"]

    clusters = summary["error_cluster_counts"]["demo/model || tr_distractor"]
    assert clusters["distractor_confusion"] >= 2
    assert clusters["invalid_format"] == 1

    assert (out_dir / "summary.json").exists()
    assert (out_dir / "summary.md").exists()
    assert (out_dir / "error_analysis.md").exists()
    assert (fig_dir / "accuracy_by_condition.png").stat().st_size > 0
    assert (fig_dir / "paired_flips.png").stat().st_size > 0
    assert (fig_dir / "confusion_matrices.png").stat().st_size > 0
