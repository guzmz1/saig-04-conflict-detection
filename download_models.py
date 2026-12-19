"""Download and locally cache all models into D:\\比赛\\04\\models for 100% offline execution."""
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO
import open_clip

OPENAI_VIT_B_32_URL = (
    "https://openaipublic.azureedge.net/clip/models/"
    "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af/ViT-B-32.pt"
)


def parallel_download(url: str, dst: Path, n_chunks: int = 8) -> None:
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=20) as r:
        total = int(r.headers["Content-Length"])
    print(f"Downloading {dst.name} ({total / 1e6:.1f} MB) with {n_chunks} parallel streams...", flush=True)
    chunk_size = (total + n_chunks - 1) // n_chunks
    t0 = time.perf_counter()

    def fetch_chunk(i: int):
        start = i * chunk_size
        end = min(total - 1, start + chunk_size - 1)
        for attempt in range(3):
            try:
                r = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
                with urllib.request.urlopen(r, timeout=180) as resp:
                    data = resp.read()
                if len(data) == (end - start + 1):
                    print(f"  chunk {i+1}/{n_chunks} done ({len(data)/1e6:.1f} MB) @ {time.perf_counter()-t0:.1f}s", flush=True)
                    return i, data
            except Exception as e:
                print(f"  chunk {i+1} retry {attempt+1}: {e}", flush=True)
                time.sleep(1)
        raise RuntimeError(f"Failed chunk {i}")

    with ThreadPoolExecutor(max_workers=n_chunks) as ex:
        parts = sorted(ex.map(fetch_chunk, range(n_chunks)), key=lambda x: x[0])

    tmp = dst.with_suffix(".part")
    with open(tmp, "wb") as f:
        for _, data in parts:
            f.write(data)
    tmp.replace(dst)
    print(f"Saved {dst} ({dst.stat().st_size / 1e6:.1f} MB) in {time.perf_counter() - t0:.1f}s", flush=True)


def main():
    print(f"[1/2] Ensuring YOLO11n-pose in {MODELS_DIR} ...")
    yolo_path = MODELS_DIR / "yolo11n-pose.pt"
    yolo = YOLO(str(yolo_path))
    print(f"YOLO11n-pose ready -> {yolo_path}")

    clip_dir = MODELS_DIR / "open_clip"
    clip_dir.mkdir(parents=True, exist_ok=True)
    raw_jit_path = clip_dir / "ViT-B-32-openai.pt"
    local_state_path = clip_dir / "vit_b_32_local.pt"

    if not local_state_path.exists():
        if not raw_jit_path.exists() or raw_jit_path.stat().st_size < 300_000_000:
            parallel_download(OPENAI_VIT_B_32_URL, raw_jit_path, n_chunks=8)
        print("[2/2] Converting OpenAI CLIP ViT-B-32 JIT checkpoint to local state_dict...")
        model, _, preprocess = open_clip.create_model_and_transforms(
            "ViT-B-32",
            pretrained=str(raw_jit_path),
        )
        model.eval()
        torch.save(model.state_dict(), local_state_path)
        print(f"Saved local offline state_dict -> {local_state_path}")
    else:
        model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained=None)
        model.load_state_dict(torch.load(str(local_state_path), map_location="cpu", weights_only=True))
        model.eval()
        print(f"Loaded existing local offline state_dict -> {local_state_path}")

    # CPU latency benchmark
    dummy = Image.fromarray(np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8))
    _ = yolo.predict(dummy, verbose=False, imgsz=640)
    with torch.no_grad():
        _ = model.encode_image(preprocess(dummy).unsqueeze(0))

    t_yolo, t_clip = [], []
    for _ in range(5):
        s = time.perf_counter()
        _ = yolo.predict(dummy, verbose=False, imgsz=640)
        t_yolo.append((time.perf_counter() - s) * 1000)

        s = time.perf_counter()
        with torch.no_grad():
            _ = model.encode_image(preprocess(dummy).unsqueeze(0))
        t_clip.append((time.perf_counter() - s) * 1000)

    print(
        f"Benchmark (CPU): YOLO11n-pose={np.mean(t_yolo):.1f}ms, "
        f"CLIP ViT-B-32={np.mean(t_clip):.1f}ms, "
        f"Total={np.mean(t_yolo) + np.mean(t_clip):.1f}ms"
    )


if __name__ == "__main__":
    main()
