import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


@pytest.fixture
def ocr(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import eval_handwriting_ocr

    return eval_handwriting_ocr


@pytest.fixture
def cli(tmp_path):
    manifest = tmp_path / "lines.jsonl"
    (tmp_path / "行.png").touch()
    row = {
        "image": "行.png",
        "ground_truth": "王明",
        "baseline_text": "王铭",
        "category": "中文人名",
    }
    manifest.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
    return ["--manifest", str(manifest), "--output-dir", str(tmp_path / "out")]


@pytest.mark.parametrize(
    ("reference", "text", "distance"),
    [("王明", "王明", 0), ("中文", "", 2), ("写", "手写字", 2), ("A 甲！", "a甲!", 3)],
)
def test_edit_distance(ocr, reference, text, distance):
    assert ocr.edit_distance(reference, text) == distance


def test_evaluate_weights_cer_by_character_and_exact_match_by_line(ocr, monkeypatch):
    samples = [
        ocr.Sample(Path("1.png"), "甲", "", "连笔"),
        ocr.Sample(Path("2.png"), "今天天气", "今天天气", "连笔"),
        ocr.Sample(Path("3.png"), "学AI", "学Ai", "中英混写"),
    ]
    clock = iter([0, 0.001, 1, 1.002, 2, 2.003])
    monkeypatch.setattr(ocr, "perf_counter", lambda: next(clock))
    recognize = Mock(side_effect=["甲", "今天气", "学AI"])
    report = ocr.evaluate(samples, recognize)
    assert report["overall"] == pytest.approx(
        {
            "samples": 3,
            "characters": 8,
            "baseline_cer": 2 / 8,
            "baseline_exact_match": 1 / 3,
            "model_cer": 1 / 8,
            "model_exact_match": 2 / 3,
            "latency_p50_ms": 2,
            "latency_p95_ms": 2.9,
        }
    )
    cursive = report["by_category"]["连笔"]
    assert cursive["samples"] == 2
    assert cursive["model_cer"] == 1 / 5
    assert cursive["baseline_exact_match"] == 0.5
    mixed = report["by_category"]["中英混写"]
    assert mixed["model_cer"] == 0
    assert mixed["latency_p95_ms"] == pytest.approx(3)


def test_dry_run_writes_baseline_only(ocr, cli, tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "paddleocr", None)
    ocr.main([*cli, "--dry-run"])
    report = json.loads((tmp_path / "out/report.json").read_text(encoding="utf-8"))
    assert report["dry_run"]
    assert report["device"] is report["peak_rss_mib"] is report["peak_vram_mib"] is None
    overall = report["overall"]
    assert overall == report["by_category"]["中文人名"]
    assert overall["baseline_cer"] == 0.5
    assert overall["baseline_exact_match"] == 0
    assert overall["model_cer"] is overall["model_exact_match"] is None
    assert overall["latency_p50_ms"] is overall["latency_p95_ms"] is None
    markdown = (tmp_path / "out/report.md").read_text(encoding="utf-8")
    assert "dry-run" in markdown
    assert "中文人名 | 1 | 2 | 50.00% | 未测" in markdown


def test_empty_manifest_has_no_scores(ocr, cli, tmp_path):
    (tmp_path / "lines.jsonl").write_text("\n", encoding="utf-8")
    ocr.main([*cli, "--dry-run"])
    report = json.loads((tmp_path / "out/report.json").read_text(encoding="utf-8"))
    assert report["by_category"] == {}
    assert report["overall"]["samples"] == 0
    assert report["overall"]["baseline_cer"] is report["overall"]["model_cer"] is None
    assert "清单为空" in (tmp_path / "out/report.md").read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "line",
    [
        "{",
        "[]",
        '{"image":"行.png","ground_truth":"甲","baseline_text":null,"category":"连笔"}',
        '{"image":"行.png","ground_truth":"","baseline_text":"甲","category":"连笔"}',
        '{"image":"missing.png","ground_truth":"甲","baseline_text":"甲","category":"连笔"}',
    ],
)
def test_invalid_input_reports_line_number(ocr, cli, tmp_path, capsys, line):
    (tmp_path / "lines.jsonl").write_text("\n" + line, encoding="utf-8")
    with pytest.raises(SystemExit, match="2"):
        ocr.main([*cli, "--dry-run"])
    assert "lines.jsonl:2" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("platform", ["linux", "darwin", "win32"])
def test_local_recognition_uses_explicit_weights_and_single_image(
    ocr, cli, tmp_path, monkeypatch, platform
):
    monkeypatch.setenv("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "False")
    monkeypatch.setattr(ocr, "sys", SimpleNamespace(platform=platform))
    resource = Mock()
    resource.getrusage.return_value.ru_maxrss = 50 * (1024**2 if platform == "darwin" else 1024)
    monkeypatch.setitem(sys.modules, "resource", resource)
    psutil = Mock()
    psutil.Process.return_value.memory_info.return_value.peak_wset = 50 * 1024**2
    monkeypatch.setitem(sys.modules, "psutil", psutil)
    model = Mock()
    model.return_value.predict.return_value = [{"rec_text": "王明"}]
    monkeypatch.setitem(sys.modules, "paddleocr", SimpleNamespace(TextRecognition=model))
    paddle = Mock()
    paddle.device.cuda.max_memory_allocated.return_value = 12 * 1024**2
    monkeypatch.setitem(sys.modules, "paddle", paddle)
    ocr.main([*cli, "--model-dir", str(tmp_path), "--device", "gpu:1"])
    assert os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] == "True"
    model.assert_called_once_with(
        model_name="PP-OCRv5_mobile_rec", model_dir=str(tmp_path), device="gpu:1"
    )
    model.return_value.predict.assert_called_once_with(input=str(tmp_path / "行.png"), batch_size=1)
    paddle.device.cuda.max_memory_allocated.assert_called_once_with("gpu:1")
    report = json.loads((tmp_path / "out/report.json").read_text(encoding="utf-8"))
    assert report["overall"]["model_exact_match"] == 1
    assert report["peak_vram_mib"] == 12
    assert report["peak_rss_mib"] == 50


def test_missing_model_or_dependencies_fails_without_downloading(
    ocr, cli, tmp_path, monkeypatch, capsys
):
    monkeypatch.setenv("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "False")
    monkeypatch.setitem(sys.modules, "paddle", None)
    with pytest.raises(SystemExit, match="2"):
        ocr.main([*cli, "--model-dir", str(tmp_path / "missing")])
    assert "inference directory not found" in capsys.readouterr().err
    with pytest.raises(SystemExit, match="2"):
        ocr.main([*cli, "--model-dir", str(tmp_path)])
    assert "paddleocr 3.x and paddlepaddle 3.x" in capsys.readouterr().err
