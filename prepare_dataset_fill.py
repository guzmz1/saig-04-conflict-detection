"""Incrementally fill missing categories (conflict, playful, normal) + build 15-frame sequence_demo.

Preserves already-downloaded open-licensed Wikimedia Commons images in MANIFEST.json.
Uses categorymembers API with polite rate-limiting to avoid HTTP 429.
"""
from __future__ import annotations

import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
MODELS_DIR = BASE_DIR / "models"
MANIFEST_PATH = DATASET_DIR / "MANIFEST.json"

USER_AGENT = "PublicSafetyConflictBench/1.1 (https://commons.wikimedia.org; academic benchmark)"

BAD_KEYWORDS = re.compile(
    r"(painting|drawing|sketch|engraving|lithograph|statue|sculpture|cartoon|comic|"
    r"illustration|poster|logo|icon|svg|map|diagram|flag|coat of arms|manuscript|"
    r"fresco|mosaic|relief|bronze|marble|woodcut|etching|cctv|surveillance|"
    r"dog|cat|horse|bird|lion|tiger|bear|deer|animal|insect|plant|flower|chimpanzee|monkey|ring_girl|belt|trophy|belt)",
    re.IGNORECASE,
)

ALLOWED_LICENSES = ("cc", "public domain", "pd", "gfdl", "bsd", "mit", "apache")

FILL_CATEGORIES: Dict[str, List[str]] = {
    "conflict": [
        "Category:Boxing_matches",
        "Category:Mixed_martial_arts",
        "Category:Muay_Thai",
        "Category:Kickboxing",
        "Category:Street_fighting",
        "Category:Riots",
        "Category:Hand-to-hand_combat",
    ],
    "playful": [
        "Category:Pillow_fights",
        "Category:Piggyback_rides",
        "Category:Water_fights",
        "Category:Laughter",
        "Category:People_playing",
    ],
    "normal": [
        "Category:Pedestrians",
        "Category:People_walking",
        "Category:People_talking",
        "Category:Crowds",
    ],
}

TARGETS = {"conflict": 14, "playful": 8, "normal": 6}


def fetch_category_files(cat_title: str, limit: int = 35) -> List[Dict[str, Any]]:
    params = {
        "action": "query",
        "generator": "categorymembers",
        "gcmtitle": cat_title,
        "gcmtype": "file",
        "gcmlimit": str(limit),
        "prop": "imageinfo",
        "iiprop": "url|extmetadata|mime|size",
        "iiurlwidth": "800",
        "format": "json",
    }
    url = "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            data = json.loads(r.read().decode("utf-8"))
    except Exception as e:
        print(f"  [warn] {cat_title}: {e}")
        return []

    out = []
    for p in data.get("query", {}).get("pages", {}).values():
        title = p.get("title", "")
        if BAD_KEYWORDS.search(title):
            continue
        ii_list = p.get("imageinfo", [])
        if not ii_list:
            continue
        ii = ii_list[0]
        if ii.get("mime", "") not in ("image/jpeg", "image/png"):
            continue
        meta = ii.get("extmetadata", {})
        lic = meta.get("LicenseShortName", {}).get("value", "")
        if not any(k in lic.lower() for k in ALLOWED_LICENSES):
            continue
        url_img = ii.get("thumburl") or ii.get("url")
        if not url_img:
            continue
        artist = re.sub(r"<[^>]+>", "", meta.get("Artist", {}).get("value", "Wikimedia Commons")).strip()[:80]
        out.append({
            "title": title,
            "url": url_img,
            "source_page": ii.get("descriptionurl", ""),
            "license": lic,
            "artist": artist,
        })
    return out


def download_bgr(url: str) -> np.ndarray | None:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=15) as r:
            raw = r.read()
        img = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None or img.shape[0] < 220 or img.shape[1] < 220:
            return None
        return img
    except Exception:
        return None


def main():
    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    yolo = YOLO(str(MODELS_DIR / "yolo11n-pose.pt"))
    seen = {
        it["title"]
        for items in manifest.get("categories", {}).values()
        for it in items
    }

    for cat, target in TARGETS.items():
        cat_dir = DATASET_DIR / cat
        cat_dir.mkdir(parents=True, exist_ok=True)
        existing = manifest.get("categories", {}).get(cat, [])
        print(f"\n=== Filling {cat}: have {len(existing)}/{target} ===")

        for wiki_cat in FILL_CATEGORIES[cat]:
            if len(existing) >= target:
                break
            time.sleep(0.8)
            cands = fetch_category_files(wiki_cat, limit=35)
            print(f"  {wiki_cat}: {len(cands)} candidates")
            for cand in cands:
                if len(existing) >= target:
                    break
                if cand["title"] in seen:
                    continue
                seen.add(cand["title"])
                img = download_bgr(cand["url"])
                if img is None:
                    continue
                res = yolo.predict(img, conf=0.30, imgsz=640, verbose=False)[0]
                n_persons = len(res.boxes) if res.boxes is not None else 0
                if n_persons < 2:
                    continue

                idx = len(existing) + 1
                fname = f"{cat}_{idx:02d}.jpg"
                cv2.imwrite(str(cat_dir / fname), img, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
                existing.append({
                    "filename": fname,
                    "rel_path": f"{cat}/{fname}",
                    "category": cat,
                    "is_conflict_gt": cat == "conflict",
                    "person_count_yolo": int(n_persons),
                    "title": cand["title"],
                    "license": cand["license"],
                    "artist": cand["artist"],
                    "source_page": cand["source_page"],
                })
                print(f"    [{len(existing):02d}/{target}] {fname} (persons={n_persons}, lic={cand['license']})")
                time.sleep(0.35)

        manifest["categories"][cat] = existing

    # Build 15-frame sequence_demo (5 calm/non-conflict + 3 conflict + 7 calm/non-conflict)
    seq_dir = DATASET_DIR / "sequence_demo"
    seq_dir.mkdir(parents=True, exist_ok=True)
    for old in seq_dir.glob("*.jpg"):
        old.unlink()
    manifest["sequence_demo"] = []

    calm_pool = (
        manifest["categories"].get("normal", [])
        + manifest["categories"].get("hugging", [])
        + manifest["categories"].get("playful", [])
    )
    conflict_pool = manifest["categories"].get("conflict", [])

    if len(calm_pool) >= 12 and len(conflict_pool) >= 3:
        seq_sources = calm_pool[:5] + conflict_pool[:3] + calm_pool[5:12]
        for i, src in enumerate(seq_sources, start=1):
            dst_name = f"frame_{i:03d}.jpg"
            img = cv2.imread(str(DATASET_DIR / src["rel_path"]))
            cv2.imwrite(str(seq_dir / dst_name), img, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            manifest["sequence_demo"].append({
                "frame_index": i - 1,
                "filename": dst_name,
                "source_category": src["category"],
                "is_conflict_gt": src["is_conflict_gt"],
                "title": src["title"],
                "license": src["license"],
                "source_page": src["source_page"],
            })
        print(f"\nBuilt sequence_demo with {len(manifest['sequence_demo'])} frames!")

    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    total = sum(len(v) for v in manifest["categories"].values())
    print(f"\nALL DONE! Total labeled images: {total} | Sequence frames: {len(manifest['sequence_demo'])}")
    for k, v in manifest["categories"].items():
        print(f"  {k:12s}: {len(v)}")


if __name__ == "__main__":
    main()
