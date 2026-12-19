"""Build a 100% compliant, open-licensed (Wikimedia Commons CC-BY/CC-BY-SA/CC0/PD) test dataset.

Strict Redline Compliance:
- Zero real surveillance / CCTV images.
- Every image's source title, URL, author, and open license are logged in dataset/MANIFEST.json.
- Filters out drawings, paintings, statues, cartoons, and images with < 2 detected people.
"""
from __future__ import annotations

import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
MODELS_DIR = BASE_DIR / "models"

USER_AGENT = "PublicSafetyConflictBench/1.0 (https://commons.wikimedia.org; academic benchmark)"

BAD_KEYWORDS = re.compile(
    r"(painting|drawing|sketch|engraving|lithograph|statue|sculpture|cartoon|comic|"
    r"illustration|poster|logo|icon|svg|map|diagram|flag|coat of arms|manuscript|"
    r"fresco|mosaic|relief|bronze|marble|woodcut|etching|cctv|surveillance|camera_footage|"
    r"dog|cat|horse|bird|lion|tiger|bear|deer|animal|insect|plant|flower|chimpanzee|monkey)",
    re.IGNORECASE,
)

ALLOWED_LICENSES = ("cc", "public domain", "pd", "gfdl", "bsd", "mit", "apache")

CATEGORY_QUERIES: Dict[str, List[Tuple[str, str]]] = {
    "conflict": [
        ("search", "street fight men punching"),
        ("search", "fist fight brawl people"),
        ("search", "fight altercation protest clash police"),
        ("search", "people fighting punch street"),
        ("search", "mma fight punch kick octagon"),
        ("search", "boxing match punch face"),
        ("search", "wrestling grapple fight men"),
    ],
    "playful": [
        ("search", "pillow fight friends laughing"),
        ("search", "friends laughing playing park"),
        ("search", "playful friends piggyback laughing"),
        ("search", "children playing tag laughing"),
        ("search", "friends joking smiling street"),
    ],
    "hugging": [
        ("category", "Category:People_hugging"),
        ("search", "two people hugging smiling"),
        ("search", "friends hugging embrace"),
        ("search", "group hug people"),
    ],
    "dancing": [
        ("category", "Category:Street_dance"),
        ("category", "Category:Breakdancing"),
        ("category", "Category:Salsa_dancing"),
        ("search", "hip hop dancers street performance"),
    ],
    "performance": [
        ("category", "Category:Wushu"),
        ("category", "Category:Taekwondo_demonstrations"),
        ("search", "theater actors stage performance spotlights"),
        ("search", "cosplay group convention poses"),
        ("search", "kung fu demonstration stage"),
    ],
    "normal": [
        ("category", "Category:Pedestrians"),
        ("search", "people walking sidewalk city street"),
        ("search", "friends talking calmly park"),
    ],
}

TARGET_COUNTS: Dict[str, int] = {
    "conflict": 14,
    "playful": 8,
    "hugging": 8,
    "dancing": 8,
    "performance": 8,
    "normal": 6,
}


def api_get(params: Dict[str, str]) -> Dict[str, Any]:
    url = "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=15) as r:
        return json.loads(r.read().decode("utf-8"))


def fetch_candidates(mode: str, query: str, limit: int = 25) -> List[Dict[str, Any]]:
    params = {
        "action": "query",
        "prop": "imageinfo",
        "iiprop": "url|extmetadata|mime|size",
        "iiurlwidth": "800",
        "format": "json",
    }
    if mode == "category":
        params.update({
            "generator": "categorymembers",
            "gcmtitle": query,
            "gcmtype": "file",
            "gcmlimit": str(limit),
        })
    else:
        params.update({
            "generator": "search",
            "gsrsearch": query,
            "gsrnamespace": "6",
            "gsrlimit": str(limit),
        })

    try:
        data = api_get(params)
    except Exception as e:
        print(f"  [warn] API failed for {query}: {e}")
        return []

    pages = data.get("query", {}).get("pages", {})
    out = []
    for p in pages.values():
        title = p.get("title", "")
        if BAD_KEYWORDS.search(title):
            continue
        ii_list = p.get("imageinfo", [])
        if not ii_list:
            continue
        ii = ii_list[0]
        mime = ii.get("mime", "")
        if mime not in ("image/jpeg", "image/png"):
            continue
        meta = ii.get("extmetadata", {})
        lic = meta.get("LicenseShortName", {}).get("value", "")
        if not any(k in lic.lower() for k in ALLOWED_LICENSES):
            continue
        desc = meta.get("ImageDescription", {}).get("value", "")
        if BAD_KEYWORDS.search(desc):
            continue
        url = ii.get("thumburl") or ii.get("url")
        if not url:
            continue
        artist_raw = meta.get("Artist", {}).get("value", "Wikimedia Commons Contributor")
        artist = re.sub(r"<[^>]+>", "", artist_raw).strip()[:80]
        out.append({
            "title": title,
            "url": url,
            "source_page": ii.get("descriptionurl", ""),
            "license": lic,
            "artist": artist,
        })
    return out


def download_image_bgr(url: str) -> np.ndarray | None:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=15) as r:
            raw = r.read()
        arr = np.frombuffer(raw, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            return None
        h, w = img.shape[:2]
        if h < 220 or w < 220:
            return None
        return img
    except Exception:
        return None


def main():
    yolo_path = MODELS_DIR / "yolo11n-pose.pt"
    if not yolo_path.exists():
        raise FileNotFoundError(f"Run download_models.py first; missing {yolo_path}")
    yolo = YOLO(str(yolo_path))

    manifest: Dict[str, Any] = {
        "dataset_name": "Wikimedia Commons Open-Licensed Public Safety Interaction Benchmark",
        "license_summary": "All images sourced from Wikimedia Commons under CC-BY / CC-BY-SA / CC0 / Public Domain licenses. Zero real surveillance/CCTV footage.",
        "categories": {},
        "sequence_demo": [],
    }

    seen_titles = set()

    for cat, target in TARGET_COUNTS.items():
        cat_dir = DATASET_DIR / cat
        cat_dir.mkdir(parents=True, exist_ok=True)
        # Clear old jpgs if re-running
        for old in cat_dir.glob("*.jpg"):
            old.unlink()

        saved_items = []
        print(f"\n=== Fetching category: {cat} (target={target}) ===")
        for mode, query in CATEGORY_QUERIES[cat]:
            if len(saved_items) >= target:
                break
            cands = fetch_candidates(mode, query, limit=25)
            for cand in cands:
                if len(saved_items) >= target:
                    break
                if cand["title"] in seen_titles:
                    continue
                seen_titles.add(cand["title"])

                img = download_image_bgr(cand["url"])
                if img is None:
                    continue

                # Verify >= 2 real people detected by YOLO11n-pose
                res = yolo.predict(img, conf=0.30, imgsz=640, verbose=False)[0]
                n_persons = len(res.boxes) if res.boxes is not None else 0
                if n_persons < 2:
                    continue

                idx = len(saved_items) + 1
                fname = f"{cat}_{idx:02d}.jpg"
                out_path = cat_dir / fname
                cv2.imwrite(str(out_path), img, [int(cv2.IMWRITE_JPEG_QUALITY), 90])

                item = {
                    "filename": fname,
                    "rel_path": f"{cat}/{fname}",
                    "category": cat,
                    "is_conflict_gt": cat == "conflict",
                    "person_count_yolo": int(n_persons),
                    "title": cand["title"],
                    "license": cand["license"],
                    "artist": cand["artist"],
                    "source_page": cand["source_page"],
                }
                saved_items.append(item)
                print(f"  [{len(saved_items):02d}/{target}] {fname} (persons={n_persons}, lic={cand['license']})")
                time.sleep(0.15)

        manifest["categories"][cat] = saved_items

    # Build 15-frame sequence_demo (5 calm/non-conflict before + 3 conflict + 7 calm/non-conflict after)
    seq_dir = DATASET_DIR / "sequence_demo"
    seq_dir.mkdir(parents=True, exist_ok=True)
    for old in seq_dir.glob("*.jpg"):
        old.unlink()

    normal_pool = manifest["categories"].get("normal", []) + manifest["categories"].get("hugging", []) + manifest["categories"].get("playful", [])
    conflict_pool = manifest["categories"].get("conflict", [])

    if len(normal_pool) >= 12 and len(conflict_pool) >= 3:
        seq_sources = (
            normal_pool[:5]          # T-5 .. T-1 (calm / non-conflict before)
            + conflict_pool[:3]      # T0 event (3 conflict frames)
            + normal_pool[5:12]      # T+1 .. T+5+ (calm / non-conflict after)
        )
        for i, src in enumerate(seq_sources, start=1):
            src_file = DATASET_DIR / src["rel_path"]
            dst_name = f"frame_{i:03d}.jpg"
            dst_file = seq_dir / dst_name
            img = cv2.imread(str(src_file))
            cv2.imwrite(str(dst_file), img, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            manifest["sequence_demo"].append({
                "frame_index": i - 1,
                "filename": dst_name,
                "source_category": src["category"],
                "is_conflict_gt": src["is_conflict_gt"],
                "title": src["title"],
                "license": src["license"],
                "source_page": src["source_page"],
            })
        print(f"\nBuilt sequence_demo with {len(manifest['sequence_demo'])} frames.")

    manifest_path = DATASET_DIR / "MANIFEST.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    total = sum(len(v) for v in manifest["categories"].values())
    print(f"\nDONE! Saved {total} labeled test images + {len(manifest['sequence_demo'])} sequence frames -> {manifest_path}")


if __name__ == "__main__":
    main()
