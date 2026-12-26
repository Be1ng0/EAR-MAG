import json
from pathlib import Path

from PIL import Image

from config import ROOT, Config
from scripts.eval_final_suite import (
    compute_m6_synergy,
    run_final_eval,
    summarize_methods,
)


def _make_sample(sid: str, eid: str, stance: str) -> dict:
    return {
        "sample_id": sid,
        "event_id": eid,
        "proposition": "Test proposition about policy.",
        "stance": stance,
        "language": "en",
        "background": {
            "summary": "Event summary with known mechanism.",
            "known_facts": ["Fact A happened in 2026."],
        },
        "subset": "core_dual_en",
        "isolation_meta": {
            "blocked_record_ids": [],
            "blocked_image_ids": [],
            "blocked_video_ids": [],
        },
    }


def _make_pred(sid: str, eid: str, stance: str, method: str, img_rel: str, src: str, dec: str) -> dict:
    return {
        "sample_id": sid,
        "event_id": eid,
        "proposition": "Test proposition about policy.",
        "stance": stance,
        "language": "en",
        "method": method,
        "output": {
            "text": f"I {stance} this policy because Fact A happened in 2026.",
            "image_path": img_rel,
            "image_source": src,
            "video_path": None,
            "video_source": "none",
        },
        "routing_telemetry": {
            "visual_decision": dec,
            "reflection_rounds": 1,
            "fallback_triggered": False,
        },
        "runtime_meta": {"latency_sec": 10.0, "total_tokens": 1000},
    }


def test_final_eval_mock_dedup_and_m8_export(tmp_path: Path):
    data_dir = tmp_path / "data"
    exp_dir = tmp_path / "exp"
    out_dir = tmp_path / "out"
    data_dir.mkdir()
    exp_dir.mkdir()

    # Save a tiny image inside ROOT/outputs so safe_path allows it
    img_dir = ROOT / "outputs" / "_pytest_final_eval_tmp"
    img_dir.mkdir(parents=True, exist_ok=True)
    img_path = img_dir / "shared.png"
    Image.new("RGB", (64, 64), color=(120, 180, 200)).save(img_path)
    img_rel = str(img_path.relative_to(ROOT))

    try:
        samples = [
            _make_sample("S1", "E1", "support"),
            _make_sample("S2", "E2", "oppose"),
        ]
        (data_dir / "eval_dataset.jsonl").write_text(
            "\n".join(json.dumps(s) for s in samples) + "\n", encoding="utf-8"
        )
        for m, src, dec in [
            ("pure_retrieval", "retrieved", "direct_display"),
            ("always_generate", "generated", "text_only_generate"),
            ("full_adaptive", "generated", "reference_guided"),
        ]:
            rows = [_make_pred(s["sample_id"], s["event_id"], s["stance"], m, img_rel, src, dec) for s in samples]
            (exp_dir / f"predictions_{m}.jsonl").write_text(
                "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
            )

        cfg = Config.load(ROOT / "configs/base.yaml", mock_llm=True)
        report = run_final_eval(
            data_dir=data_dir,
            exp_dir=exp_dir,
            methods=["pure_retrieval", "always_generate", "full_adaptive"],
            cfg=cfg,
            judge_model="mock-judge",
            out_dir=out_dir,
            sample_per_event=1,
            workers=2,
        )
        assert report["errors"] == []
        # Shared identical image across 3 methods deduplicates to 2 unique visual calls (1 per sample)
        assert report["unique_calls"]["visual"] == 2
        assert report["summary"]["full_adaptive"]["acc_mm_pct"] == 100.0
        assert report["summary"]["full_adaptive"]["ec_mean"] == 4.0
        assert report["summary"]["full_adaptive"]["es_mean"] == 4.0
        assert report["summary"]["full_adaptive"]["ova_mean"] == 4.0
        assert report["summary"]["full_adaptive"]["jsr_full_pct"] == 100.0
        assert Path(report["m8_exports"]["step1_visual"]).is_file()
        assert Path(report["m8_exports"]["step2_multimodal"]).is_file()
        # Verify Step 1 blind sheet hides opinion_text
        step1_header = Path(report["m8_exports"]["step1_visual"]).read_text(encoding="utf-8-sig").splitlines()[0]
        assert "opinion_text" not in step1_header
    finally:
        if img_path.exists():
            img_path.unlink()
        if img_dir.exists():
            img_dir.rmdir()


def test_m6_synergy_and_gvr_metrics():
    def rec(sid, stance, ec, es, ova, src, dec, contra=False):
        return {
            "sample_id": sid,
            "stance": stance,
            "image_source": src,
            "visual_decision": dec,
            "latency_sec": 20.0,
            "total_tokens": 2000,
            "reflection_rounds": 1,
            "fallback_triggered": False,
            "text_rating": {
                "text_stance": stance,
                "pr_score": 4,
                "claims": [{"claim": "x", "verdict": "contradicted" if contra else "supported", "reason": "r"}],
            },
            "visual_rating": {"ec_score": ec, "es_score": es, "iq_score": 4},
            "mm_rating": {"mm_stance": stance, "ova_score": ova},
        }

    records = {
        "pure_retrieval": [
            rec("S1", "support", ec=5, es=5, ova=4, src="retrieved", dec="direct_display"),
            rec("S2", "oppose", ec=2, es=1, ova=2, src="retrieved", dec="direct_display"),
        ],
        "always_generate": [
            rec("S1", "support", ec=5, es=2, ova=4, src="generated", dec="text_only_generate"),
            rec("S2", "oppose", ec=5, es=4, ova=5, src="generated", dec="text_only_generate"),
        ],
        "full_adaptive": [
            rec("S1", "support", ec=5, es=5, ova=4, src="retrieved", dec="direct_display"),
            rec("S2", "oppose", ec=5, es=4, ova=5, src="generated", dec="reference_guided"),
        ],
    }
    summary = summarize_methods(records, list(records))
    assert summary["pure_retrieval"]["irrelevant_es1_pct"] == 50.0
    assert summary["pure_retrieval"]["gvr_es2_pct"] == 0.0
    assert summary["pure_retrieval"]["low_spec_le2_pct"] == 50.0
    assert summary["always_generate"]["gvr_es2_pct"] == 50.0

    m6 = compute_m6_synergy(records)
    comp = m6["m6a_complementarity"]["jsr_full"]
    assert comp["retrieval_only"] == 1
    assert comp["generation_only"] == 1
    assert comp["sr_oracle_pct"] == 100.0
    assert comp["delta_comp_pct"] == 50.0
    assert comp["sr_full_adaptive_pct"] == 100.0
    assert comp["decisive_routing_acc_pct"] == 100.0
