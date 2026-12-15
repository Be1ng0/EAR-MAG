"""Self-contained synthetic smoke test. Does not require personal data or a network."""

import json

from PIL import Image, ImageDraw

from config import Config
from schemas.dataset_io import EvalSample, KBMediaItem, KBTextItem
from schemas.prediction_io import MODES
from scripts.build_mock_from_cleaned import write_rows
from scripts.preview import preview
from scripts.run_batch import experiment, run
from scripts.run_eaig import run_pair
from scripts.validate_outputs import summarize, validate


def fixture(root):
    kb = root / "internal_media_kb"
    kb.mkdir(parents=True, exist_ok=True)
    event = "SYNTH_LIBRARY"
    claim = "阅览室应推行预约座位后到场扫码签到的制度。"
    samples = [
        EvalSample(
            sample_id="library_" + stance,
            event_id=event,
            subset="core_dual_zh",
            language="zh",
            background={
                "summary": "虚构案例。阅览室计划试行预约座位，到场扫码签到。",
                "known_facts": ["阅览室计划试行预约座位", "到场扫码签到"],
            },
            proposition=claim,
            stance=stance,
            isolation_meta={"blocked_record_ids": ["held"], "blocked_image_ids": ["private_image"]},
        )
        for stance in ("support", "oppose")
    ]
    texts = [
        KBTextItem(
            record_id=identifier,
            event_id=event,
            text=text,
            language="zh",
            record_type="comment_arg",
            stance_by_proposition={claim: stance},
        )
        for identifier, stance, text in [
            ("t1", "support", "提前预约阅览室座位，能少花点时间找座。"),
            ("t2", "oppose", "临时来阅览室的人怎么办？如果手机没电了也没法扫码签到。"),
            ("held", "oppose", "隔离测试。绝不应出现在候选中。"),
        ]
    ]
    # Synthetic test fixture. No real library or scannable codes.
    image = Image.new("RGB", (640, 384), "#efede5")
    draw = ImageDraw.Draw(image)
    for x in (80, 360):
        draw.rounded_rectangle((x + 60, 246, x + 150, 320), radius=20, fill="#386961")
        draw.rounded_rectangle((x, 65, x + 205, 240), radius=8, fill="#bb865a")
        draw.rectangle((x + 15, 82, x + 70, 139), fill="white")
        draw.text((x + 32, 94), "A" if x == 80 else "B", fill="#193434", font_size=24)
    image.save(kb / "desk.png")
    item = KBMediaItem(
        media_id="desks",
        record_id="r1",
        event_id=event,
        media_type="image",
        media_path="desk.png",
        visual_caption="阅览室两张书桌，桌面左上角各有一张座位标记。",
        tags=["neutral", "scene"],
    )
    write_rows(root / "eval_dataset.jsonl", [s.model_dump() for s in samples])
    write_rows(kb / "kb_text.jsonl", [r.model_dump() for r in texts])
    write_rows(kb / "kb_media.jsonl", [item.model_dump()])
    return root


def demo(exp):
    cfg = Config.load(
        mock_llm=True,
        mock_media=True,
        enable_video=False,
        enable_web_search=False,
        generation_candidates=3,
    )
    cfg.embedding_model = None
    data = fixture(exp / "fixture")
    report = {}
    for mode in MODES:
        if run(cfg, data, exp, mode):
            raise RuntimeError(mode)
        report[mode] = summarize(validate(data, exp, mode).values())
    preview(data, exp)
    rows = run_pair(cfg, data, exp / "predictions_zero_shot.jsonl", exp / "paired", 3)
    print(
        "Synthetic mock only:",
        sum(m["n"] for m in report.values()),
        "predictions,",
        len(rows),
        "paired groups",
    )
    print(exp / "index.html")
    (exp / "checks.json").write_text(json.dumps(report, indent=2))
    return rows


if __name__ == "__main__":
    demo(experiment("synthetic"))
