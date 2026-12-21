"""Export validated predictions keyed by the original task_id, without private traces."""

import hashlib
import json
import sys
from argparse import ArgumentParser
from pathlib import Path
from typing import Literal

from pydantic import ConfigDict

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from baselines.eaig_baseline import METHOD as EAIG_ADAPTED  # noqa: E402
from baselines.eaig_baseline import audit_eaig_adapted  # noqa: E402
from baselines.interleave_thinker_baseline import (  # noqa: E402
    METHOD as INTERLEAVE_THINKER,
)
from baselines.interleave_thinker_baseline import audit_interleave_thinker  # noqa: E402
from config import ROOT  # noqa: E402
from schemas.dataset_io import EvalSample, Identity, Strict, read_rows, safe_path, unique  # noqa: E402
from schemas.prediction_io import MODES, Output  # noqa: E402
from scripts.run_baselines import BASELINES, audit_baseline, save_text  # noqa: E402
from scripts.run_batch import experiment, modes  # noqa: E402
from scripts.validate_outputs import require, validate  # noqa: E402

SUPPORTED_METHODS = (*MODES, *BASELINES, "llm_i_adapted", EAIG_ADAPTED, INTERLEAVE_THINKER)


class IsolationTelemetry(Strict):
    model_config = ConfigDict(extra="ignore")

    leakage_check_passed: bool


class LLMIExportRow(Identity):
    model_config = ConfigDict(extra="ignore")

    method: Literal["llm_i_adapted"]
    output: Output
    routing_telemetry: IsolationTelemetry


def audit_llm_i(data, exp):
    samples = unique(read_rows(data / "eval_dataset.jsonl", EvalSample))
    require(samples, "empty evaluation set")
    rows = unique(read_rows(exp / "predictions_llm_i_adapted.jsonl", LLMIExportRow))
    require(rows.keys() == samples.keys(), f"Sample ID mismatch: {rows.keys() ^ samples.keys()}")
    for sid, row in rows.items():
        sample = samples[sid]
        require(
            all(getattr(row, key) == getattr(sample, key) for key in Identity.model_fields),
            f"llm_i_adapted/{sid}: identity mismatch",
        )
        require(row.routing_telemetry.leakage_check_passed, f"llm_i_adapted/{sid}: isolation flag false")
        for rel in (row.output.image_path, row.output.video_path):
            if rel:
                require(
                    safe_path(exp.parent.parent, rel).is_file(), f"Missing saved media for {sid}: {rel}"
                )
    return rows


def export(data, exp, mode):
    require(mode in SUPPORTED_METHODS, f"Unsupported method: {mode}")
    index = json.loads((data.with_name(data.name + "_scoring") / "task_index.json").read_text())
    manifest = json.loads((exp / f"manifest_{mode}.json").read_text())
    hashes = manifest["sha256"]
    for name in ("eval_dataset.jsonl", "batch.json"):
        source = data / name
        if name == "batch.json" and name not in hashes and not source.exists():
            continue
        require(
            source.is_file() and hashes.get(name) == hashlib.sha256(source.read_bytes()).hexdigest(),
            f"Dataset changed: {name}",
        )
    if mode in BASELINES:
        rows = audit_baseline(data, exp, mode)
    elif mode == "llm_i_adapted":
        rows = audit_llm_i(data, exp)
    elif mode == EAIG_ADAPTED:
        rows = audit_eaig_adapted(data, exp)
    elif mode == INTERLEAVE_THINKER:
        rows = audit_interleave_thinker(data, exp)
    else:
        rows = validate(data, exp, mode)
    require(rows.keys() == index.keys(), "Task index mismatch")
    cfg = manifest["config"]
    backend = "simulation" if cfg["mock_llm"] or cfg["mock_media"] else "live"
    path = exp / f"evaluation_{backend}_{mode}.jsonl"
    lines = []
    for sid, meta in index.items():
        row = rows[sid]
        record = dict(
            task_id=sid,
            target_id=meta["target_id"],
            event_id=row.event_id,
            subset=row.subset,
            language=row.language,
            stance=row.stance,
            method=mode,
            backend=backend,
            output=row.output.model_dump(),
        )
        lines.append(json.dumps(record, ensure_ascii=False) + "\n")
    save_text(path, "".join(lines))
    print(path, len(rows))


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/mock")
    parser.add_argument("--exp_name", default="demo")
    parser.add_argument("--mode", choices=[*SUPPORTED_METHODS, "all", "all_present"], default="all")
    args = parser.parse_args(argv)
    exp = experiment(args.exp_name)
    methods = modes(args.mode)
    if args.mode == "all_present":
        methods = [
            method for method in SUPPORTED_METHODS if (exp / f"predictions_{method}.jsonl").is_file()
        ]
    for method in methods:
        export(args.data, exp, method)


if __name__ == "__main__":
    main()
