"""Offline Self-Test Evaluation Script for #04 Physical Conflict Prompt System.

Measures:
- Conflict Recall (>= 80% target)
- Hard-Negative FPR across playful/hugging/dancing/performance (<= 10% target)
- Single-Image Processing Latency (<= 1.0s target)
- Generates results/eval_report.json and results/eval_charts.png
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from core.engine import ConflictPromptEngine

DATASET_DIR = BASE_DIR / "dataset"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

HARD_NEG_CATS = ["playful", "hugging", "dancing", "performance"]
ALL_CATS = ["conflict", "playful", "hugging", "dancing", "performance", "normal"]


def main():
    manifest_path = DATASET_DIR / "MANIFEST.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Dataset manifest not found: {manifest_path}")

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    engine = ConflictPromptEngine(models_dir=MODELS_DIR)

    # Warmup once on first available image so cold-start JIT doesn't skew latency stats
    for cat in ALL_CATS:
        items = manifest.get("categories", {}).get(cat, [])
        if items:
            warm_img = cv2.imread(str(DATASET_DIR / items[0]["rel_path"]))
            if warm_img is not None:
                engine.analyze_image(warm_img, filename="warmup.jpg", return_annotated=False)
                break

    records: List[Dict[str, Any]] = []
    per_cat: Dict[str, Dict[str, Any]] = {}

    for cat in ALL_CATS:
        items = manifest.get("categories", {}).get(cat, [])
        tp_or_fp = 0
        latencies = []
        risk_scores = []

        for item in items:
            img_path = DATASET_DIR / item["rel_path"]
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            dec, _ = engine.analyze_image(img, filename=item["filename"], return_annotated=False)
            pred_conflict = dec.is_conflict_prompt
            gt_conflict = (cat == "conflict")
            if pred_conflict:
                tp_or_fp += 1
            latencies.append(dec.total_ms)
            risk_scores.append(dec.risk_score)
            records.append({
                "category": cat,
                "filename": item["filename"],
                "gt_conflict": gt_conflict,
                "pred_conflict": pred_conflict,
                "risk_score": dec.risk_score,
                "conflict_prob": dec.semantic.conflict_prob,
                "hard_neg_top": dec.semantic.hard_negative_top,
                "hard_neg_max": dec.semantic.hard_negative_max_prob,
                "person_count": dec.pose.person_count,
                "pose_intensity": dec.pose.pose_intensity_score,
                "total_ms": dec.total_ms,
                "reason": dec.reason,
            })

        n = len(latencies)
        per_cat[cat] = {
            "count": n,
            "prompted_count": tp_or_fp,
            "prompt_rate": round(tp_or_fp / n, 4) if n else 0.0,
            "avg_risk_score": round(float(np.mean(risk_scores)), 4) if risk_scores else 0.0,
            "avg_ms": round(float(np.mean(latencies)), 2) if latencies else 0.0,
        }

    # Compute core competition metrics
    conflict_recs = [r for r in records if r["category"] == "conflict"]
    hard_neg_recs = [r for r in records if r["category"] in HARD_NEG_CATS]
    all_neg_recs = [r for r in records if r["category"] != "conflict"]

    tp = sum(1 for r in conflict_recs if r["pred_conflict"])
    fn = len(conflict_recs) - tp
    recall = tp / len(conflict_recs) if conflict_recs else 0.0

    fp_hard = sum(1 for r in hard_neg_recs if r["pred_conflict"])
    fpr_hard = fp_hard / len(hard_neg_recs) if hard_neg_recs else 0.0

    fp_all = sum(1 for r in all_neg_recs if r["pred_conflict"])
    fpr_all = fp_all / len(all_neg_recs) if all_neg_recs else 0.0

    precision = tp / (tp + fp_all) if (tp + fp_all) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    accuracy = (tp + (len(all_neg_recs) - fp_all)) / len(records) if records else 0.0

    all_ms = [r["total_ms"] for r in records]
    mean_ms = float(np.mean(all_ms)) if all_ms else 0.0
    p95_ms = float(np.percentile(all_ms, 95)) if all_ms else 0.0
    max_ms = float(np.max(all_ms)) if all_ms else 0.0

    report = {
        "dataset_name": manifest.get("dataset_name"),
        "total_images": len(records),
        "conflict_threshold": engine.conflict_threshold,
        "margin_threshold": engine.margin_threshold,
        "metrics": {
            "conflict_recall": round(recall, 4),
            "conflict_tp": tp,
            "conflict_total": len(conflict_recs),
            "hard_negative_fpr": round(fpr_hard, 4),
            "hard_negative_fp": fp_hard,
            "hard_negative_total": len(hard_neg_recs),
            "overall_fpr": round(fpr_all, 4),
            "precision": round(precision, 4),
            "f1_score": round(f1, 4),
            "accuracy": round(accuracy, 4),
            "latency_mean_ms": round(mean_ms, 2),
            "latency_p95_ms": round(p95_ms, 2),
            "latency_max_ms": round(max_ms, 2),
        },
        "targets_met": {
            "recall_ge_80pct": recall >= 0.80,
            "hard_neg_fpr_le_10pct": fpr_hard <= 0.10,
            "latency_le_1000ms": max_ms <= 1000.0,
        },
        "per_category": per_cat,
        "records": records,
    }

    report_path = RESULTS_DIR / "eval_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    # Generate summary chart
    _plot_charts(report, RESULTS_DIR / "eval_charts.png")

    print("\n================ OFFLINE SELF-TEST REPORT ================")
    print(f"Total Images           : {len(records)}")
    print(f"Conflict Recall        : {recall*100:.1f}% ({tp}/{len(conflict_recs)})  [Target >= 80%] -> {'PASS' if recall >= 0.80 else 'FAIL'}")
    print(f"Hard-Negative FPR      : {fpr_hard*100:.1f}% ({fp_hard}/{len(hard_neg_recs)}) [Target <= 10%] -> {'PASS' if fpr_hard <= 0.10 else 'FAIL'}")
    print(f"Precision / F1 / Acc   : {precision*100:.1f}% / {f1*100:.1f}% / {accuracy*100:.1f}%")
    print(f"Latency (Mean/P95/Max) : {mean_ms:.1f}ms / {p95_ms:.1f}ms / {max_ms:.1f}ms [Target <= 1000ms] -> {'PASS' if max_ms <= 1000 else 'FAIL'}")
    print("----------------------------------------------------------")
    for cat in ALL_CATS:
        c = per_cat[cat]
        print(f"  {cat:12s}: prompted={c['prompted_count']:2d}/{c['count']:2d} ({c['prompt_rate']*100:5.1f}%), avg_risk={c['avg_risk_score']:.3f}, avg_ms={c['avg_ms']:.1f}ms")
    print("==========================================================")

    # Print any missed conflicts or false positives for inspection
    misses = [r for r in conflict_recs if not r["pred_conflict"]]
    fps = [r for r in all_neg_recs if r["pred_conflict"]]
    if misses:
        print("\nMissed Conflicts (FN):")
        for r in misses:
            print(f"  {r['filename']}: risk={r['risk_score']:.3f}, p_conf={r['conflict_prob']:.3f}, top_hn={r['hard_neg_top']}({r['hard_neg_max']:.3f}), persons={r['person_count']}")
    if fps:
        print("\nFalse Positives (FP):")
        for r in fps:
            print(f"  [{r['category']}] {r['filename']}: risk={r['risk_score']:.3f}, p_conf={r['conflict_prob']:.3f}, top_hn={r['hard_neg_top']}({r['hard_neg_max']:.3f}), persons={r['person_count']}")


def _plot_charts(report: Dict[str, Any], out_path: Path):
    plt.style.use("dark_background")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=140)
    fig.patch.set_facecolor("#0f172a")

    # Left: Prompt rate per category
    cats = ALL_CATS
    rates = [report["per_category"][c]["prompt_rate"] * 100 for c in cats]
    colors = ["#f97316" if c == "conflict" else "#38bdf8" for c in cats]
    ax = axes[0]
    ax.set_facecolor("#1e293b")
    bars = ax.bar(cats, rates, color=colors, width=0.58)
    ax.axhline(80, color="#22c55e", linestyle="--", linewidth=1.2, label="Recall Target (80%)")
    ax.axhline(10, color="#ef4444", linestyle="--", linewidth=1.2, label="FP Target (10%)")
    ax.set_ylim(0, 112)
    ax.set_ylabel("Conflict Prompt Rate (%)")
    ax.set_title("Prompt Rate by Category (Conflict vs Hard Negatives)")
    ax.legend(fontsize=8, loc="upper right")
    for bar, val in zip(bars, rates):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 2.5, f"{val:.0f}%", ha="center", va="bottom", fontsize=9, color="#f8fafc")

    # Right: Latency distribution
    ax2 = axes[1]
    ax2.set_facecolor("#1e293b")
    ms_list = [r["total_ms"] for r in report["records"]]
    ax2.hist(ms_list, bins=12, color="#38bdf8", edgecolor="#0f172a", alpha=0.88)
    ax2.axvline(1000, color="#ef4444", linestyle="--", linewidth=1.5, label="Limit (1000 ms)")
    mean_ms = report["metrics"]["latency_mean_ms"]
    ax2.axvline(mean_ms, color="#22c55e", linestyle="-", linewidth=1.5, label=f"Mean ({mean_ms:.0f} ms)")
    ax2.set_xlabel("Processing Time per Image (ms)")
    ax2.set_ylabel("Image Count")
    ax2.set_title("Single-Image Offline Latency Distribution")
    ax2.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(str(out_path), facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__ == "__main__":
    main()
