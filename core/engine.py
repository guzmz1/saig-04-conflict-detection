"""Dual-Stream Conflict Prompt Engine & 5+1+5 Snapshot Evidence Manager.

Strict Redline Compliance:
1. No face recognition, no identity comparison, no personal identity output.
2. All outputs are strictly advisory prompts ('疑似冲突提示，待人工复核') for human review.
   The system NEVER auto-adjudicates or triggers automatic enforcement.
3. 100% local offline inference; zero third-party cloud uploads.
"""
from __future__ import annotations

import base64
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .pose_analyzer import PoseAnalysisResult, PoseAnalyzer
from .semantic_analyzer import CATEGORY_LABELS_ZH, SemanticAnalysisResult, SemanticAnalyzer

COMPLIANCE_NOTICE = (
    "【合规提示】本结果仅作人工复核提示，系统不做人脸识别、不做身份比对、"
    "不输出任何身份信息、不自动定性、不自动处置，请由人工值守员复核确认。"
)


@dataclass
class FrameDecision:
    frame_id: str
    filename: str
    is_conflict_prompt: bool
    prompt_label: str
    risk_score: float
    predicted_category: str
    predicted_category_zh: str
    pose: PoseAnalysisResult
    semantic: SemanticAnalysisResult
    total_ms: float
    reason: str
    compliance_notice: str = COMPLIANCE_NOTICE

    def to_dict(self) -> Dict[str, Any]:
        return {
            "frame_id": self.frame_id,
            "filename": self.filename,
            "is_conflict_prompt": self.is_conflict_prompt,
            "prompt_label": self.prompt_label,
            "risk_score": self.risk_score,
            "predicted_category": self.predicted_category,
            "predicted_category_zh": self.predicted_category_zh,
            "total_ms": self.total_ms,
            "pose_ms": self.pose.elapsed_ms,
            "semantic_ms": self.semantic.elapsed_ms,
            "person_count": self.pose.person_count,
            "close_pair_count": self.pose.close_pair_count,
            "max_pair_iou": self.pose.max_pair_iou,
            "min_norm_dist": self.pose.min_norm_dist,
            "limb_intrusion_score": self.pose.limb_intrusion_score,
            "raised_limb_score": self.pose.raised_limb_score,
            "pose_intensity_score": self.pose.pose_intensity_score,
            "semantic_probs": self.semantic.probs,
            "semantic_probs_zh": {
                CATEGORY_LABELS_ZH[k]: v for k, v in self.semantic.probs.items()
            },
            "hard_negative_top": self.semantic.hard_negative_top,
            "hard_negative_top_zh": CATEGORY_LABELS_ZH[self.semantic.hard_negative_top],
            "hard_negative_max_prob": self.semantic.hard_negative_max_prob,
            "reason": self.reason,
            "review_status": "PENDING_HUMAN_REVIEW" if self.is_conflict_prompt else "NO_ALERT",
            "compliance_notice": self.compliance_notice,
        }


def encode_bgr_to_base64_jpeg(image_bgr: np.ndarray, quality: int = 85, max_width: int = 960) -> str:
    h, w = image_bgr.shape[:2]
    if w > max_width:
        scale = max_width / float(w)
        image_bgr = cv2.resize(image_bgr, (max_width, int(h * scale)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


class ConflictPromptEngine:
    """Fuses Stream A (YOLO11n-pose) + Stream B (OpenCLIP ViT-B-32) for offline conflict prompts."""

    def __init__(
        self,
        models_dir: str | Path,
        conflict_threshold: float = 0.32,
        margin_threshold: float = 0.02,
    ):
        self.models_dir = Path(models_dir)
        self.pose_analyzer = PoseAnalyzer(self.models_dir / "yolo11n-pose.pt")
        self.semantic_analyzer = SemanticAnalyzer(
            self.models_dir / "open_clip" / "vit_b_32_local.pt"
        )
        self.conflict_threshold = conflict_threshold
        self.margin_threshold = margin_threshold

    def analyze_image(
        self,
        image_bgr: np.ndarray,
        filename: str = "upload.jpg",
        privacy_blur: bool = True,
        return_annotated: bool = True,
    ) -> Tuple[FrameDecision, Optional[np.ndarray]]:
        t0 = time.perf_counter()
        pose_res = self.pose_analyzer.analyze(image_bgr)
        sem_res = self.semantic_analyzer.analyze(image_bgr, pose_res.interaction_crop_box)

        p_conflict = sem_res.conflict_prob
        p_hard_neg = sem_res.hard_negative_max_prob
        p_normal = sem_res.probs.get("normal", 0.0)
        margin = p_conflict - max(p_hard_neg, p_normal)

        # Multi-person requirement (#11): physical conflict requires >= 2 people
        # Allow high-confidence fallback only if severe occlusion hides a second bbox
        if pose_res.person_count >= 2:
            multi_person_factor = 1.0
        elif pose_res.person_count == 1 and p_conflict >= 0.72:
            multi_person_factor = 0.80
        else:
            multi_person_factor = 0.35

        # Fuse semantic discrimination + spatial pose interaction
        pose_bonus = 0.14 * pose_res.pose_intensity_score if margin > -0.05 else 0.0
        raw_risk = (0.86 * p_conflict + pose_bonus) * multi_person_factor
        # Suppress when a hard negative (playful/hugging/dancing/performance) clearly wins
        if p_hard_neg > p_conflict:
            raw_risk *= 0.65

        risk_score = round(float(np.clip(raw_risk, 0.0, 1.0)), 4)

        is_prompt = (
            risk_score >= self.conflict_threshold
            and margin >= self.margin_threshold
            and (pose_res.person_count >= 2 or p_conflict >= 0.75)
        )

        if is_prompt:
            prompt_label = "疑似激烈肢体冲突提示（待人工复核）"
            pred_cat = "conflict"
            reason = (
                f"检测到 {pose_res.person_count} 人"
                f"（近距交互对 {pose_res.close_pair_count}，姿态强度 {pose_res.pose_intensity_score:.2f}），"
                f"语义冲突概率 {p_conflict:.1%} 高于非冲突类别"
                f"（最高 {CATEGORY_LABELS_ZH[sem_res.hard_negative_top]} {p_hard_neg:.1%}），"
                f"触发人工复核提示。"
            )
        else:
            pred_cat = sem_res.top_category if sem_res.top_category != "conflict" else sem_res.hard_negative_top
            if pose_res.person_count < 2 and sem_res.top_category == "conflict":
                pred_cat = "normal"
                reason = f"画面仅检测到 {pose_res.person_count} 人，未构成多人肢体冲突条件。"
            elif p_hard_neg >= p_conflict:
                reason = (
                    f"判定偏向非冲突互动：{CATEGORY_LABELS_ZH[sem_res.hard_negative_top]}（{p_hard_neg:.1%}），"
                    f"已抑制误报（冲突概率 {p_conflict:.1%}）。"
                )
            else:
                reason = (
                    f"综合冲突风险分 {risk_score:.2f} 低于提示阈值 {self.conflict_threshold:.2f}，"
                    f"归类为 {CATEGORY_LABELS_ZH[pred_cat]}。"
                )
            prompt_label = f"常规/非冲突：{CATEGORY_LABELS_ZH[pred_cat]}"

        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        decision = FrameDecision(
            frame_id=uuid.uuid4().hex[:10],
            filename=filename,
            is_conflict_prompt=is_prompt,
            prompt_label=prompt_label,
            risk_score=risk_score,
            predicted_category=pred_cat,
            predicted_category_zh=CATEGORY_LABELS_ZH[pred_cat],
            pose=pose_res,
            semantic=sem_res,
            total_ms=total_ms,
            reason=reason,
        )

        annotated = None
        if return_annotated:
            annotated = PoseAnalyzer.annotate_image(
                image_bgr, pose_res, is_conflict_prompt=is_prompt, privacy_blur=privacy_blur
            )

        return decision, annotated

    def analyze_sequence(
        self,
        frames: List[Tuple[str, np.ndarray]],
        privacy_blur: bool = True,
        window_before: int = 5,
        window_after: int = 5,
        event_merge_gap: int = 5,
    ) -> Dict[str, Any]:
        """Analyze an ordered image sequence and bundle before-5 + trigger + after-5 snapshots (#13)."""
        frame_decisions: List[FrameDecision] = []
        annotated_frames: List[np.ndarray] = []

        for fname, img in frames:
            dec, ann = self.analyze_image(img, filename=fname, privacy_blur=privacy_blur, return_annotated=True)
            frame_decisions.append(dec)
            annotated_frames.append(ann if ann is not None else img)

        # Group contiguous/nearby triggered frames into discrete conflict prompt events
        triggered_indices = [i for i, d in enumerate(frame_decisions) if d.is_conflict_prompt]
        events: List[Dict[str, Any]] = []

        if triggered_indices:
            clusters: List[List[int]] = [[triggered_indices[0]]]
            for idx in triggered_indices[1:]:
                if idx - clusters[-1][-1] <= event_merge_gap:
                    clusters[-1].append(idx)
                else:
                    clusters.append([idx])

            for ev_num, cluster in enumerate(clusters, start=1):
                # Pick peak-risk frame in cluster as trigger anchor T0
                t0_idx = max(cluster, key=lambda i: frame_decisions[i].risk_score)
                start_idx = max(0, t0_idx - window_before)
                end_idx = min(len(frames) - 1, t0_idx + window_after)

                before_list = []
                for i in range(start_idx, t0_idx):
                    rel = i - t0_idx  # e.g. -5..-1
                    before_list.append({
                        "index": i,
                        "offset": f"T{rel}",
                        "filename": frame_decisions[i].filename,
                        "risk_score": frame_decisions[i].risk_score,
                        "image_b64": encode_bgr_to_base64_jpeg(annotated_frames[i], quality=80, max_width=420),
                    })

                after_list = []
                for i in range(t0_idx + 1, end_idx + 1):
                    rel = i - t0_idx  # e.g. +1..+5
                    after_list.append({
                        "index": i,
                        "offset": f"T+{rel}",
                        "filename": frame_decisions[i].filename,
                        "risk_score": frame_decisions[i].risk_score,
                        "image_b64": encode_bgr_to_base64_jpeg(annotated_frames[i], quality=80, max_width=420),
                    })

                trigger_frame_info = {
                    "index": t0_idx,
                    "offset": "T0 (触发帧)",
                    "filename": frame_decisions[t0_idx].filename,
                    "risk_score": frame_decisions[t0_idx].risk_score,
                    "reason": frame_decisions[t0_idx].reason,
                    "image_b64": encode_bgr_to_base64_jpeg(annotated_frames[t0_idx], quality=88, max_width=720),
                }

                # Build stitched 5+1+5 evidence strip image
                strip_bgr = self._build_snapshot_strip(
                    annotated_frames, frame_decisions, t0_idx, window_before, window_after
                )

                events.append({
                    "event_id": f"EVT-{ev_num:02d}-{uuid.uuid4().hex[:6].upper()}",
                    "trigger_index": t0_idx,
                    "cluster_indices": cluster,
                    "before_count": len(before_list),
                    "after_count": len(after_list),
                    "total_snapshots": len(before_list) + 1 + len(after_list),
                    "before_frames": before_list,
                    "trigger_frame": trigger_frame_info,
                    "after_frames": after_list,
                    "strip_image_b64": encode_bgr_to_base64_jpeg(strip_bgr, quality=85, max_width=1600),
                    "review_status": "PENDING_HUMAN_REVIEW",
                    "compliance_notice": COMPLIANCE_NOTICE,
                })

        avg_ms = round(float(np.mean([d.total_ms for d in frame_decisions])) if frame_decisions else 0.0, 2)
        return {
            "total_frames": len(frames),
            "triggered_frame_count": len(triggered_indices),
            "event_count": len(events),
            "avg_ms_per_frame": avg_ms,
            "frames": [
                {
                    **d.to_dict(),
                    "index": i,
                    "thumb_b64": encode_bgr_to_base64_jpeg(annotated_frames[i], quality=75, max_width=320),
                }
                for i, d in enumerate(frame_decisions)
            ],
            "events": events,
            "compliance_notice": COMPLIANCE_NOTICE,
        }

    @staticmethod
    def _build_snapshot_strip(
        annotated_frames: List[np.ndarray],
        decisions: List[FrameDecision],
        t0_idx: int,
        before: int = 5,
        after: int = 5,
    ) -> np.ndarray:
        """Create a clean 2-row visual evidence sheet: Top=Before 5 + T0, Bottom=After 5."""
        tw, th = 260, 175
        pad = 10
        header_h = 34

        def make_tile(idx: Optional[int], tag: str, is_trigger: bool = False) -> np.ndarray:
            tile = np.full((th + 26, tw, 3), (26, 30, 38), dtype=np.uint8)
            if idx is not None and 0 <= idx < len(annotated_frames):
                img = cv2.resize(annotated_frames[idx], (tw, th), interpolation=cv2.INTER_AREA)
                tile[26:, :] = img
                score_txt = f"{tag} | risk={decisions[idx].risk_score:.2f}"
            else:
                score_txt = f"{tag} | (边界无帧)"
            border_col = (0, 140, 255) if is_trigger else (90, 105, 130)
            cv2.rectangle(tile, (0, 0), (tw - 1, th + 25), border_col, 3 if is_trigger else 1)
            cv2.putText(
                tile,
                score_txt,
                (6, 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (0, 200, 255) if is_trigger else (225, 232, 240),
                1,
                cv2.LINE_AA,
            )
            return tile

        row1_tiles = [
            make_tile(t0_idx - k if (t0_idx - k) >= 0 else None, f"T-{k}")
            for k in range(before, 0, -1)
        ] + [make_tile(t0_idx, "T0 [TRIGGER]", is_trigger=True)]

        row2_tiles = [
            make_tile(t0_idx + k if (t0_idx + k) < len(annotated_frames) else None, f"T+{k}")
            for k in range(1, after + 1)
        ]
        # Pad row 2 to 6 columns with a summary info card
        info_tile = np.full((th + 26, tw, 3), (18, 24, 34), dtype=np.uint8)
        cv2.rectangle(info_tile, (0, 0), (tw - 1, th + 25), (0, 180, 220), 1)
        lines = [
            "5+1+5 EVIDENCE STRIP",
            f"Trigger: {decisions[t0_idx].filename}",
            f"Risk Score: {decisions[t0_idx].risk_score:.2f}",
            f"Persons: {decisions[t0_idx].pose.person_count}",
            "Status: HUMAN REVIEW",
            "No Face ID / Offline",
        ]
        for li, line in enumerate(lines):
            cv2.putText(
                info_tile,
                line,
                (12, 34 + li * 26),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (200, 225, 245) if li > 0 else (0, 210, 255),
                1,
                cv2.LINE_AA,
            )
        row2_tiles.append(info_tile)

        cols = 6
        tile_h = th + 26
        canvas_w = cols * tw + (cols + 1) * pad
        canvas_h = header_h + 2 * tile_h + 3 * pad
        canvas = np.full((canvas_h, canvas_w, 3), (14, 17, 23), dtype=np.uint8)

        cv2.putText(
            canvas,
            f"CONFLICT PROMPT SNAPSHOT PACK (BEFORE 5 + T0 + AFTER 5) | PENDING HUMAN REVIEW",
            (pad, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (0, 200, 255),
            2,
            cv2.LINE_AA,
        )

        for c, tile in enumerate(row1_tiles):
            x = pad + c * (tw + pad)
            y = header_h + pad
            canvas[y : y + tile_h, x : x + tw] = tile

        for c, tile in enumerate(row2_tiles):
            x = pad + c * (tw + pad)
            y = header_h + 2 * pad + tile_h
            canvas[y : y + tile_h, x : x + tw] = tile

        return canvas
