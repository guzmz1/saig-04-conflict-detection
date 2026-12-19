"""Local Offline Web Application for #04 Physical Conflict Prompt System.

Features:
- 100% local offline execution (zero cloud API uploads, zero external CDN assets).
- Single-image instant test ("导师现场换图测") with skeleton overlay & head privacy blur.
- Image-sequence / batch monitor with automatic Before-5 + Trigger + After-5 snapshot strip.
- Human-in-the-loop review queue (strictly advisory prompts; never auto-adjudicates).
"""
from __future__ import annotations

import json
import os
import platform
import sqlite3
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from core.engine import COMPLIANCE_NOTICE, ConflictPromptEngine, encode_bgr_to_base64_jpeg

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
DATASET_DIR = BASE_DIR / "dataset"
RESULTS_DIR = BASE_DIR / "results"
STATIC_DIR = BASE_DIR / "static"
REVIEW_LOG_PATH = RESULTS_DIR / "review_log.json"
DB_PATH = RESULTS_DIR / "saig04_reviews.db"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def _init_sqlite() -> None:
    with sqlite3.connect(DB_PATH, timeout=15) as con:
        con.execute("PRAGMA journal_mode=WAL")
        con.execute(
            """CREATE TABLE IF NOT EXISTS review_records(
                item_id TEXT PRIMARY KEY,
                payload TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )"""
        )


_init_sqlite()

app = FastAPI(title="公共安全视觉AI #04 — 激烈肢体冲突提示与人工复核系统")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

_engine: Optional[ConflictPromptEngine] = None
_review_queue: List[Dict[str, Any]] = []


def get_engine() -> ConflictPromptEngine:
    global _engine
    if _engine is None:
        _engine = ConflictPromptEngine(models_dir=MODELS_DIR)
    return _engine


def _load_review_log() -> List[Dict[str, Any]]:
    try:
        with sqlite3.connect(DB_PATH, timeout=15) as con:
            rows = con.execute("SELECT payload FROM review_records ORDER BY rowid ASC").fetchall()
            if rows:
                return [json.loads(r[0]) for r in rows]
    except Exception:
        pass
    if REVIEW_LOG_PATH.exists():
        try:
            with open(REVIEW_LOG_PATH, "r", encoding="utf-8") as f:
                items = json.load(f)
            if items:
                _save_review_log(items)
            return items
        except Exception:
            return []
    return []


def _save_review_log(items: List[Dict[str, Any]]) -> None:
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with sqlite3.connect(DB_PATH, timeout=15) as con:
        con.execute("DELETE FROM review_records")
        for idx, it in enumerate(items):
            iid = str(it.get("item_id") or it.get("id") or f"item-{idx}")
            con.execute(
                "INSERT OR REPLACE INTO review_records(item_id, payload, updated_at) VALUES(?,?,?)",
                (iid, json.dumps(it, ensure_ascii=False), now),
            )
    with open(REVIEW_LOG_PATH, "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False, indent=2)


_review_queue = _load_review_log()


class ReviewSubmitRequest(BaseModel):
    item_id: str
    decision: str  # "CONFIRMED_CONFLICT" | "FALSE_POSITIVE_PLAYFUL" | "FALSE_POSITIVE_HUG" | "FALSE_POSITIVE_DANCE" | "FALSE_POSITIVE_PERF" | "OBSERVE"
    reviewer_note: str = ""


def _decode_upload_to_bgr(raw_bytes: bytes) -> np.ndarray:
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="无法解码图片文件，请上传 JPG/PNG/BMP/WebP 图片。")
    return img


@app.on_event("startup")
def startup_warmup():
    eng = get_engine()
    dummy = np.zeros((480, 640, 3), dtype=np.uint8)
    eng.analyze_image(dummy, filename="warmup.jpg", return_annotated=False)


@app.get("/")
def index():
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/health")
def health():
    eng = get_engine()
    return {
        "status": "ready",
        "offline_mode": True,
        "device": "CUDA GPU" if torch.cuda.is_available() else f"CPU ({platform.processor() or 'x86_64'})",
        "models": [
            {"name": "YOLO11n-pose", "role": "多人检测与17点人体骨骼姿态交互分析（无身份识别）", "license": "AGPL-3.0"},
            {"name": "OpenCLIP ViT-B-32 (laion2b_s34b_b79k)", "role": "局部+全局语义场景行为辨别（冲突 vs 打闹/拥抱/跳舞/表演）", "license": "MIT"},
        ],
        "thresholds": {
            "conflict_threshold": eng.conflict_threshold,
            "margin_threshold": eng.margin_threshold,
        },
        "compliance_notice": COMPLIANCE_NOTICE,
    }


@app.post("/api/analyze/single")
async def analyze_single(
    file: UploadFile = File(...),
    privacy_blur: bool = Form(True),
):
    raw = await file.read()
    img = _decode_upload_to_bgr(raw)
    eng = get_engine()
    dec, ann = eng.analyze_image(
        img,
        filename=file.filename or "upload.jpg",
        privacy_blur=privacy_blur,
        return_annotated=True,
    )
    res = dec.to_dict()
    res["annotated_image_b64"] = encode_bgr_to_base64_jpeg(ann if ann is not None else img, quality=88, max_width=960)

    # If conflict prompt triggered, add to human review queue
    if dec.is_conflict_prompt:
        entry = {
            "item_id": f"SINGLE-{dec.frame_id}",
            "source_type": "单图检测",
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "filename": dec.filename,
            "risk_score": dec.risk_score,
            "person_count": dec.pose.person_count,
            "reason": dec.reason,
            "status": "PENDING_HUMAN_REVIEW",
            "human_decision": None,
            "reviewer_note": "",
            "thumb_b64": encode_bgr_to_base64_jpeg(ann if ann is not None else img, quality=75, max_width=320),
        }
        _review_queue.insert(0, entry)
        del _review_queue[50:]
        _save_review_log(_review_queue)
        res["review_item_id"] = entry["item_id"]

    return JSONResponse(res)


@app.post("/api/analyze/sample")
def analyze_sample(rel_path: str = Form(...), privacy_blur: bool = Form(True)):
    target = (DATASET_DIR / rel_path).resolve()
    if not str(target).startswith(str(DATASET_DIR.resolve())) or not target.exists():
        raise HTTPException(status_code=404, detail="样本图片不存在")
    img = cv2.imread(str(target))
    if img is None:
        raise HTTPException(status_code=400, detail="无法读取样本图片")
    eng = get_engine()
    dec, ann = eng.analyze_image(img, filename=target.name, privacy_blur=privacy_blur, return_annotated=True)
    res = dec.to_dict()
    res["annotated_image_b64"] = encode_bgr_to_base64_jpeg(ann if ann is not None else img, quality=88, max_width=960)
    res["sample_rel_path"] = rel_path
    return JSONResponse(res)


@app.get("/api/demo/samples")
def list_demo_samples():
    manifest_path = DATASET_DIR / "MANIFEST.json"
    if not manifest_path.exists():
        return {"categories": {}}
    with open(manifest_path, "r", encoding="utf-8") as f:
        m = json.load(f)
    compact = {}
    for cat, items in m.get("categories", {}).items():
        compact[cat] = [
            {
                "filename": it["filename"],
                "rel_path": it["rel_path"],
                "license": it.get("license", ""),
                "person_count": it.get("person_count_yolo", 0),
            }
            for it in items[:6]
        ]
    return {"dataset_name": m.get("dataset_name", ""), "categories": compact}


@app.post("/api/analyze/sequence")
async def analyze_sequence(
    files: List[UploadFile] = File(...),
    privacy_blur: bool = Form(True),
):
    if len(files) < 1:
        raise HTTPException(status_code=400, detail="请至少上传 1 张图片")
    sorted_files = sorted(files, key=lambda f: f.filename or "")
    frames = []
    for f in sorted_files[:40]:
        raw = await f.read()
        img = _decode_upload_to_bgr(raw)
        frames.append((f.filename or "frame.jpg", img))

    eng = get_engine()
    result = eng.analyze_sequence(frames, privacy_blur=privacy_blur, window_before=5, window_after=5)
    _enqueue_sequence_events(result, source_type="上传序列抓拍")
    return JSONResponse(result)


@app.post("/api/demo/sequence")
def run_demo_sequence(privacy_blur: bool = Form(True)):
    seq_dir = DATASET_DIR / "sequence_demo"
    paths = sorted(seq_dir.glob("*.jpg"))
    if not paths:
        raise HTTPException(status_code=404, detail="内置演示序列不存在，请先运行 prepare_dataset.py")
    frames = []
    for p in paths:
        img = cv2.imread(str(p))
        if img is not None:
            frames.append((p.name, img))
    eng = get_engine()
    result = eng.analyze_sequence(frames, privacy_blur=privacy_blur, window_before=5, window_after=5)
    _enqueue_sequence_events(result, source_type="内置15帧演示序列")
    return JSONResponse(result)


def _enqueue_sequence_events(seq_result: Dict[str, Any], source_type: str):
    for ev in seq_result.get("events", []):
        entry = {
            "item_id": ev["event_id"],
            "source_type": f"{source_type}（前{ev['before_count']}+触发+后{ev['after_count']}抓拍）",
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "filename": ev["trigger_frame"]["filename"],
            "risk_score": ev["trigger_frame"]["risk_score"],
            "person_count": seq_result["frames"][ev["trigger_index"]]["person_count"],
            "reason": ev["trigger_frame"]["reason"],
            "status": "PENDING_HUMAN_REVIEW",
            "human_decision": None,
            "reviewer_note": "",
            "thumb_b64": ev["trigger_frame"]["image_b64"],
        }
        _review_queue.insert(0, entry)
    del _review_queue[50:]
    _save_review_log(_review_queue)


@app.get("/api/review/queue")
def get_review_queue():
    return {"items": _review_queue, "compliance_notice": COMPLIANCE_NOTICE}


@app.post("/api/review/submit")
def submit_review(req: ReviewSubmitRequest):
    for item in _review_queue:
        if item["item_id"] == req.item_id:
            item["status"] = "REVIEWED"
            item["human_decision"] = req.decision
            item["reviewer_note"] = req.reviewer_note
            item["reviewed_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            _save_review_log(_review_queue)
            return {"ok": True, "item": item}
    raise HTTPException(status_code=404, detail="复核记录不存在")


@app.get("/api/eval/report")
def get_eval_report():
    rp = RESULTS_DIR / "eval_report.json"
    if not rp.exists():
        return {"available": False}
    with open(rp, "r", encoding="utf-8") as f:
        data = json.load(f)
    return {"available": True, "report": data}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="127.0.0.1", port=8004, reload=False)
