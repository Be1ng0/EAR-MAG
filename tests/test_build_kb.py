import json
import subprocess
import zipfile
from pathlib import Path

import imageio_ffmpeg
from PIL import Image

from config import ROOT
from retriever.isolation_filter import IsolationFilter
from schemas.dataset_io import EvalSample, ICLExample, KBMediaItem, KBTextItem, read_rows, unique
from scripts.build_kb import build_kb, load_only_events
from scripts.import_eval import build_kb as import_build_kb
from scripts.import_eval import digest


def _make_png(path: Path, color=(40, 120, 200)):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (24, 24), color).save(path)


def _make_mp4(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:s=64x64:d=0.2",
            "-pix_fmt",
            "yuv420p",
            str(path),
        ],
        check=True,
    )


def test_build_kb_multisource_folders_zip_dedup_and_filtering(tmp_path):
    src = tmp_path / "raw_packages"

    # 1) Standard cleaned.json with usable/unusable/event_consistent images + duplicate later
    ev1_dir = src / "E_EVT_01"
    _make_png(ev1_dir / "media/images/img_ok.png", (10, 20, 30))
    _make_png(ev1_dir / "media/images/img_bad_usable.png", (40, 50, 60))
    _make_png(ev1_dir / "media/images/img_bad_event.png", (70, 80, 90))
    (ev1_dir / "data").mkdir(parents=True)
    (ev1_dir / "data/cleaned.json").write_text(
        json.dumps(
            {
                "events": [{"event_id": "E_EVT_01", "language": "zh", "summary": "事件一摘要"}],
                "targets": [
                    {
                        "target_id": "T1_V01",
                        "statement": "应当推行方案一",
                        "statement_type": "opinion",
                    }
                ],
                "records": [
                    {
                        "record_id": "R1",
                        "event_id": "E_EVT_01",
                        "source": {"type": "post", "url": "https://example.org/p/1"},
                        "content": {
                            "text": "我支持方案一，效果明显。",
                            "images": [
                                {"image_id": "IMG_1", "file_path": "media/images/img_ok.png"},
                                {"image_id": "IMG_2", "file_path": "media/images/img_bad_usable.png"},
                                {"image_id": "IMG_3", "file_path": "media/images/img_bad_event.png"},
                            ],
                            "videos": [],
                        },
                        "annotations": [
                            {"target_id": "T1_V01", "holder_type": "author", "stance": "support"}
                        ],
                        "media_labels": {
                            "images": [
                                {
                                    "image_id": "IMG_1",
                                    "usable": "crop",
                                    "event_consistent": "yes",
                                    "watermark": "weibo",
                                    "scene": "城市街道",
                                    "visual_stance": "neutral",
                                    "prompt": "街道实拍照片",
                                    "on_screen_text": ["公示牌"],
                                },
                                {
                                    "image_id": "IMG_2",
                                    "usable": "no",
                                    "event_consistent": "yes",
                                    "prompt": "模糊废图",
                                },
                                {
                                    "image_id": "IMG_3",
                                    "usable": "yes",
                                    "event_consistent": "no",
                                    "prompt": "无关广告图",
                                },
                            ],
                            "videos": [],
                        },
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf8",
    )

    # 2) Duplicate lower-priority standalone JSON for R1 + new record R2 with alternate field names
    (src / "standalone_extra.json").write_text(
        json.dumps(
            {
                "events": [{"event_id": "E_EVT_01", "language": "zh"}],
                "targets": [{"target_id": "T1_V01", "statement": "应当推行方案一"}],
                "records": [
                    {
                        "record_id": "R1",
                        "event_id": "E_EVT_01",
                        "text": "重复记录应被去重",
                        "source_url": "https://example.org/p/1_dup",
                    },
                    {
                        "record_id": "R2",
                        "event_id": "E_EVT_01",
                        "text": "补充背景信息一条。",
                        "source_url": "https://example.org/p/2",
                    },
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf8",
    )

    # 3) Zip package with dataset_final.json + inline media label + top-level images
    zip_path = src / "pkg_evt2.zip"
    img_z = tmp_path / "zip_src.png"
    _make_png(img_z, (200, 100, 50))
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.write(img_z, "pkg/media/zip_photo.png")
        zf.writestr(
            "pkg/data/dataset_final.json",
            json.dumps(
                {
                    "events": [{"event_id": "E_EVT_02", "language": "en"}],
                    "targets": [
                        {
                            "target_id": "T2_V01",
                            "statement": "Policy two should pass.",
                            "statement_type": "opinion",
                        }
                    ],
                    "records": [
                        {
                            "record_id": "R3",
                            "event_id": "E_EVT_02",
                            "text": "Policy two creates unnecessary overhead.",
                            "source_url": "https://example.org/p/3",
                            "annotations": [{"target_id": "T2_V01", "stance": "oppose"}],
                            "images": [
                                {
                                    "image_id": "IMG_Z1",
                                    "file_path": "media/zip_photo.png",
                                    "usable": "yes",
                                    "event_consistent": "yes",
                                    "visual_caption": "Town hall meeting room",
                                    "ocr_text": "NOTICE",
                                    "scene": "hall",
                                    "watermark": "no",
                                    "visual_stance": "oppose",
                                }
                            ],
                        }
                    ],
                },
                ensure_ascii=False,
            ),
        )

    # 4) step1_2_final.json & 已复核数据.json in subfolders
    for fname, eid, rid in [
        ("step1_2_final.json", "E_EVT_03", "R4"),
        ("已复核数据.json", "E_EVT_04", "R5"),
        ("dataset.json", "E_EVT_05", "R6"),
        ("step1_2_draft.json", "E_EVT_06", "R7"),
    ]:
        p = src / eid / fname
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(
            json.dumps(
                {
                    "events": [{"event_id": eid}],
                    "targets": [],
                    "records": [{"record_id": rid, "event_id": eid, "text": f"Text for {eid}"}],
                },
                ensure_ascii=False,
            ),
            encoding="utf8",
        )

    out_kb = tmp_path / "internal_media_kb"
    report = build_kb([src], out_kb, skip_video_frames=True)

    assert report["totals"]["events"] == 6
    assert report["totals"]["text"] == 7
    assert report["totals"]["images"] == 2
    assert report["totals"]["skipped_unusable_media"] == 2
    assert report["totals"]["duplicate_records"] == 1

    texts = unique(read_rows(out_kb / "kb_text.jsonl", KBTextItem), "record_id")
    media = unique(read_rows(out_kb / "kb_media.jsonl", KBMediaItem), "media_id")
    assert set(texts) == {"R1", "R2", "R3", "R4", "R5", "R6", "R7"}
    assert texts["R1"].source_url == "https://example.org/p/1"
    assert texts["R1"].stance_by_proposition == {"应当推行方案一": "support"}
    assert texts["R1"].record_type == "comment_arg"
    assert texts["R2"].record_type == "no_stance_bg"
    assert texts["R3"].language == "en"

    assert set(media) == {"IMG_1", "IMG_Z1"}
    assert "usable:crop" in media["IMG_1"].tags
    assert "watermark:weibo" in media["IMG_1"].tags
    assert "城市街道" in media["IMG_1"].tags
    assert "neutral" in media["IMG_1"].tags
    assert media["IMG_1"].ocr_text == "公示牌"
    assert media["IMG_1"].source_url == "https://example.org/p/1"
    assert (out_kb / media["IMG_Z1"].media_path).is_file()
    assert media["IMG_Z1"].ocr_text == "NOTICE"
    assert "oppose" in media["IMG_Z1"].tags


def test_build_kb_video_keyframes_and_skip_flag(tmp_path):
    src = tmp_path / "vid_pkg"
    _make_mp4(src / "media/videos/clip.mp4")
    (src / "data").mkdir(parents=True)
    (src / "data/cleaned.json").write_text(
        json.dumps(
            {
                "events": [{"event_id": "E_VID_01", "language": "zh"}],
                "targets": [],
                "records": [
                    {
                        "record_id": "VR1",
                        "event_id": "E_VID_01",
                        "source": {"type": "video_post", "url": "https://example.org/v/1"},
                        "content": {
                            "text": "视频正文",
                            "images": [],
                            "videos": [
                                {"video_id": "VID_1", "file_path": "media/videos/clip.mp4"}
                            ],
                        },
                        "annotations": [],
                        "media_labels": {
                            "images": [],
                            "videos": [
                                {
                                    "video_id": "VID_1",
                                    "prompt": "蓝色测试画面",
                                    "on_screen_text": ["标题一"],
                                    "visual_style": "realistic",
                                }
                            ],
                        },
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf8",
    )

    out_with_kf = tmp_path / "kb_kf"
    rep_kf = build_kb([src], out_with_kf, skip_video_frames=False)
    assert rep_kf["totals"]["videos"] == 1
    assert rep_kf["totals"]["video_keyframes"] == 1
    assert rep_kf["totals"]["video_frame_errors"] == 0
    media_kf = unique(read_rows(out_with_kf / "kb_media.jsonl", KBMediaItem), "media_id")
    assert set(media_kf) == {"VID_1", "KF_VID_1"}
    assert media_kf["KF_VID_1"].media_type == "video_keyframe"
    assert media_kf["KF_VID_1"].parent_video_id == "VID_1"
    with Image.open(out_with_kf / media_kf["KF_VID_1"].media_path) as im:
        assert im.size == (64, 64)

    out_skip = tmp_path / "kb_skip"
    rep_skip = build_kb([src], out_skip, skip_video_frames=True)
    assert rep_skip["totals"]["videos"] == 1
    assert rep_skip["totals"]["video_keyframes"] == 0

    (src / "media/videos/clip.mp4").write_bytes(b"invalid video")
    out_bad = tmp_path / "kb_bad"
    rep_bad = build_kb([src], out_bad)
    assert rep_bad["totals"]["videos"] == 1
    assert rep_bad["totals"]["video_keyframes"] == 0
    assert rep_bad["totals"]["video_frame_errors"] == 1
    error, = rep_bad["video_frame_errors"]
    assert error["event_id"] == "E_VID_01"
    assert error["media_id"] == "VID_1"
    assert error["error"]
    assert not list(out_bad.rglob("KF_*.jpg"))


def test_build_kb_dataset_b_zip(tmp_path):
    image = tmp_path / "crop.png"
    video = tmp_path / "clip.mp4"
    _make_png(image)
    _make_mp4(video)
    folder = "数据集B/T001/E_TEST_01"
    post_url = "https://example.org/posts/1"
    video_url = "https://example.org/videos/1"
    statement = "保留这项政策"
    video_entry = {
        "video_id": "VID_SHARED",
        "file_path": "media/videos/clip.mp4",
        "url": "https://example.org/media/legacy",
    }
    video_label = {
        "video_id": "VID_SHARED",
        "source_url": video_url,
        "prompt": "蓝色视频",
        "on_screen_text": ["标题", "字幕"],
        "stances": [{"target_id": "T001_V01", "stance": "oppose"}],
        "scene": "视频场景",
        "presentation_form": "访谈",
        "visual_style": "实拍",
    }
    first = {
        "record_id": "R_FIRST",
        "source": {"url": post_url},
        "content": {
            "text": "This is the original post.",
            "images": [{"image_id": "IMG_CROP", "file_path": "media/images/crop.png"}],
            "videos": [video_entry],
        },
        "annotations": [{"target_id": "T001_V01", "stance": "support"}],
        "media_labels": {
            "images": [
                {
                    "image_id": "IMG_CROP",
                    "prompt": "裁剪后的图片",
                    "usable": "crop",
                    "scene": "图片场景",
                    "presentation_form": "截图",
                    "visual_style": "写实",
                    "visual_stance": "支持",
                    "text_relation": "互补",
                }
            ],
            "videos": [video_label],
        },
    }
    dataset = {
        "event": {"summary": "事件摘要"},
        "event_id": "E_TEST_01",
        "language": "zh",
        "targets": [{"target_id": "T001_V01", "statement": statement}],
        "records": [
            first,
            {
                "record_id": "R_REPLY",
                "content": {"text": "转发评论", "videos": [video_entry]},
                "media_labels": {"videos": [video_label]},
            },
        ],
    }
    stale = {"record_id": "R_FIRST", "content": {"text": "旧版本"}}
    index = {"record_id": "R_INDEX", "content": {"text": "索引内容"}}
    archive = tmp_path / "dataset_b.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("数据集B/manifest.json", json.dumps({**dataset, "records": [index]}))
        bundle.writestr("数据集B/T001/topic_index.json", json.dumps({**dataset, "records": [index]}))
        bundle.writestr(f"{folder}/cleaned.json", json.dumps({**dataset, "records": [stale]}))
        bundle.writestr(f"{folder}/dataset_b.json", json.dumps(dataset))
        bundle.write(image, f"{folder}/media/images/crop.png")
        bundle.write(video, f"{folder}/media/videos/clip.mp4")

    out = tmp_path / "kb"
    report = build_kb([archive], out, only_events={"E_TEST_01"})
    assert report["sources_scanned"] == [
        f"{archive}::{folder}/dataset_b.json",
        f"{archive}::{folder}/cleaned.json",
    ]
    assert report["only_events"]["all_covered"]
    assert report["totals"]["duplicate_media"] == 1
    assert report["totals"]["skipped_missing_media"] == 0
    assert report["totals"]["video_frame_errors"] == 0

    texts = unique(read_rows(out / "kb_text.jsonl", KBTextItem), "record_id")
    assert set(texts) == {"R_FIRST", "R_REPLY"}
    assert texts["R_FIRST"].event_id == "E_TEST_01"
    assert texts["R_FIRST"].language == "zh"
    assert texts["R_FIRST"].text == first["content"]["text"]
    assert texts["R_FIRST"].source_url == post_url
    assert texts["R_FIRST"].stance_by_proposition == {statement: "support"}

    media = unique(read_rows(out / "kb_media.jsonl", KBMediaItem), "media_id")
    assert set(media) == {"IMG_CROP", "VID_SHARED", "KF_VID_SHARED"}
    crop = media["IMG_CROP"]
    assert crop.media_type == "image"
    assert crop.visual_caption == "裁剪后的图片"
    assert crop.source_url == post_url
    assert set(crop.tags) == {"usable:crop", "图片场景", "截图", "写实", "支持", "互补"}
    for media_id, media_type in (("VID_SHARED", "video"), ("KF_VID_SHARED", "video_keyframe")):
        item = media[media_id]
        assert item.media_type == media_type
        assert item.event_id == "E_TEST_01"
        assert item.record_id == "R_FIRST"
        assert item.parent_text == first["content"]["text"]
        assert item.source_url == video_url
        assert item.visual_caption == video_label["prompt"]
        assert item.ocr_text == "标题 字幕"
        assert item.stance_by_proposition == {statement: "oppose"}
        assert set(item.tags) == {"视频场景", "访谈", "实拍"}
    assert media["KF_VID_SHARED"].parent_video_id == "VID_SHARED"
    assert all((out / item.media_path).is_file() for item in media.values())
    with Image.open(out / media["KF_VID_SHARED"].media_path) as keyframe:
        assert keyframe.size == (64, 64)


def test_build_kb_event_map_only_events_and_import_eval_isolation(tmp_path):
    src = tmp_path / "bus_pkg"
    _make_png(src / "media/images/keep.png", (10, 200, 30))
    _make_png(src / "media/images/blocked_by_id.png", (200, 10, 10))
    _make_png(src / "media/images/blocked_by_hash.png", (99, 88, 77))
    _make_mp4(src / "media/videos/blocked_vid.mp4")

    ref_img = tmp_path / "ref_dup.png"
    _make_png(ref_img, (99, 88, 77))

    (src / "data").mkdir(parents=True)
    (src / "data/cleaned.json").write_text(
        json.dumps(
            {
                "events": [{"event_id": "E_HZ_BUS_01", "language": "zh"}],
                "targets": [],
                "records": [
                    {
                        "record_id": "REC_KEEP",
                        "event_id": "E_HZ_BUS_01",
                        "source": {"url": "https://example.org/keep"},
                        "content": {
                            "text": "可以保留的真实评论",
                            "images": [
                                {"image_id": "IMG_KEEP", "file_path": "media/images/keep.png"},
                                {
                                    "image_id": "IMG_HASH_DUP",
                                    "file_path": "media/images/blocked_by_hash.png",
                                },
                            ],
                            "videos": [],
                        },
                        "media_labels": {"images": [], "videos": []},
                    },
                    {
                        "record_id": "REC_BLOCKED_ID",
                        "event_id": "E_HZ_BUS_01",
                        "source": {"url": "https://example.org/b1"},
                        "content": {
                            "text": "被 record_id 屏蔽",
                            "images": [
                                {
                                    "image_id": "IMG_BLOCKED",
                                    "file_path": "media/images/blocked_by_id.png",
                                }
                            ],
                            "videos": [],
                        },
                    },
                    {
                        "record_id": "REC_BLOCKED_URL",
                        "event_id": "E_HZ_BUS_01",
                        "source": {"url": "https://example.org/blocked_url#frag"},
                        "content": {"text": "被 URL 屏蔽", "images": [], "videos": []},
                    },
                    {
                        "record_id": "REC_BLOCKED_VID",
                        "event_id": "E_HZ_BUS_01",
                        "source": {"url": "https://example.org/v_ok"},
                        "content": {
                            "text": "视频被屏蔽但其正文允许",
                            "images": [],
                            "videos": [
                                {"video_id": "VID_BLOCKED", "file_path": "media/videos/blocked_vid.mp4"}
                            ],
                        },
                    },
                    {
                        "record_id": "REC_OTHER_EVT",
                        "event_id": "E_OTHER_99",
                        "content": {"text": "其他事件应被 only-events 过滤"},
                    },
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf8",
    )

    eval_sample = EvalSample(
        sample_id="EVAL_HZ_BUS_V02_support",
        event_id="E_HZ_BUS_RESP_01",
        subset="core_dual_zh",
        proposition="响应式停靠值得推行。",
        stance="support",
        background={"summary": "杭州公交实行响应式停靠。", "known_facts": []},
        isolation_meta={
            "blocked_record_ids": ["REC_BLOCKED_ID"],
            "blocked_image_ids": ["IMG_BLOCKED"],
            "blocked_video_ids": ["VID_BLOCKED"],
            "blocked_source_urls": ["https://example.org/blocked_url"],
            "blocked_media_source_urls": [],
        },
    )
    eval_path = tmp_path / "eval_dataset.jsonl"
    eval_path.write_text(eval_sample.model_dump_json() + "\n", encoding="utf8")

    raw_kb = tmp_path / "raw_kb"
    only_events = load_only_events(eval_path)
    report = build_kb(
        [src],
        raw_kb,
        event_map={"E_HZ_BUS_01": "E_HZ_BUS_RESP_01"},
        only_events=only_events,
        skip_video_frames=False,
    )
    assert report["only_events"]["all_covered"] is True
    assert list(report["by_event"]) == ["E_HZ_BUS_RESP_01"]

    isolated_kb = tmp_path / "isolated_kb"
    refs = [{"text": "某个参考答案文本"}]
    cov = import_build_kb(raw_kb, isolated_kb, [eval_sample], refs, {digest(ref_img)})
    assert cov["text"]["E_HZ_BUS_RESP_01"] == 2  # REC_KEEP + REC_BLOCKED_VID text
    assert cov["media"]["E_HZ_BUS_RESP_01"] == 1  # only IMG_KEEP survives (VID_BLOCKED & KF_VID_BLOCKED & IMG_HASH_DUP filtered)

    iso_texts = list(read_rows(isolated_kb / "kb_text.jsonl", KBTextItem))
    iso_media = list(read_rows(isolated_kb / "kb_media.jsonl", KBMediaItem))
    assert {r.record_id for r in iso_texts} == {"REC_KEEP", "REC_BLOCKED_VID"}
    assert [m.media_id for m in iso_media] == ["IMG_KEEP"]
    assert IsolationFilter(eval_sample.isolation_meta).audit(iso_texts + iso_media)


def test_icl_examples_default_schema_and_no_leakage():
    path = ROOT / "configs/icl_examples_default.json"
    raw = json.loads(path.read_text(encoding="utf8"))
    assert isinstance(raw, list) and len(raw) == 4
    validated = [ICLExample.model_validate(item).model_dump() for item in raw]

    languages = [x["language"] for x in validated]
    routes = [x["route"] for x in validated]
    assert languages.count("zh") == 2 and languages.count("en") == 2
    assert "RETRIEVE_DISPLAY" in routes and "PLAN_GENERATE" in routes

    eval_path = ROOT / "data/paper_20261215/eval_dataset.jsonl"
    if eval_path.is_file():
        samples = list(read_rows(eval_path, EvalSample))
        paper_events = {s.event_id.lower() for s in samples}
        paper_props = {s.proposition.strip().lower() for s in samples}
        forbidden_keywords = [
            "waymo",
            "kalshi",
            "cop31",
            "bonaparte",
            "riemann",
            "iphone duo",
            "prop 134",
            "c-41",
            "maid",
            "杭州公交",
            "响应式停靠",
            "汽车改装",
            "金龙动物园",
            "零元面馆",
            "王玉雯",
            "单依纯",
            "山姆",
            "外卖骑手",
            "超龄劳动者",
            "高铁吸烟",
            "取消早读",
            "暖心视频",
            "ai短剧",
        ]
        blob = json.dumps(validated, ensure_ascii=False).lower()
        for eid in paper_events:
            assert eid not in blob
        for item in validated:
            assert item["proposition"].strip().lower() not in paper_props
        for kw in forbidden_keywords:
            assert kw not in blob
