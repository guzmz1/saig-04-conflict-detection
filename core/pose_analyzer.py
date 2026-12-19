"""Stream A: Local Multi-Person Pose & Spatial Interaction Analyzer (YOLO11n-pose).

Strict Redline Compliance:
- Body bounding boxes and 17 COCO body keypoints ONLY.
- Zero face recognition, zero identity matching, zero personal identity output.
- Optional head/face privacy Gaussian mosaic blur enabled by default for visual output.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
from ultralytics import YOLO

# COCO 17-keypoint skeleton connections
SKELETON_EDGES = [
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),        # shoulders & arms
    (5, 11), (6, 12), (11, 12),                      # torso
    (11, 13), (13, 15), (12, 14), (14, 16),          # legs
]


@dataclass
class PersonPose:
    person_idx: int  # Anonymous index only (1, 2, ...), never an identity
    bbox: Tuple[float, float, float, float]  # x1, y1, x2, y2
    confidence: float
    keypoints: np.ndarray  # shape (17, 3) -> x, y, conf


@dataclass
class PoseAnalysisResult:
    person_count: int
    persons: List[PersonPose] = field(default_factory=list)
    close_pair_count: int = 0
    max_pair_iou: float = 0.0
    min_norm_dist: float = 9.9
    limb_intrusion_score: float = 0.0
    raised_limb_score: float = 0.0
    pose_intensity_score: float = 0.0
    closest_pair_indices: Optional[Tuple[int, int]] = None
    interaction_crop_box: Optional[Tuple[int, int, int, int]] = None  # x1, y1, x2, y2
    elapsed_ms: float = 0.0


def _box_iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(1.0, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
    return float(inter / (area_a + area_b - inter + 1e-6))


def _point_in_box(px: float, py: float, box: Tuple[float, float, float, float], pad_ratio: float = 0.08) -> bool:
    w = box[2] - box[0]
    h = box[3] - box[1]
    return (
        (box[0] - w * pad_ratio) <= px <= (box[2] + w * pad_ratio)
        and (box[1] - h * pad_ratio) <= py <= (box[3] + h * pad_ratio)
    )


class PoseAnalyzer:
    """Offline YOLO11n-pose multi-person interaction analyzer."""

    def __init__(self, model_path: str | Path, conf_threshold: float = 0.28):
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"Local pose model not found: {self.model_path}")
        self.conf_threshold = conf_threshold
        self.model = YOLO(str(self.model_path))

    def analyze(self, image_bgr: np.ndarray) -> PoseAnalysisResult:
        import time

        t0 = time.perf_counter()
        h_img, w_img = image_bgr.shape[:2]

        results = self.model.predict(
            image_bgr,
            conf=self.conf_threshold,
            imgsz=640,
            verbose=False,
        )
        r = results[0]

        persons: List[PersonPose] = []
        if r.boxes is not None and len(r.boxes) > 0:
            boxes_xyxy = r.boxes.xyxy.cpu().numpy()
            confs = r.boxes.conf.cpu().numpy()
            kpts_xy = r.keypoints.xy.cpu().numpy() if r.keypoints is not None else None
            kpts_conf = r.keypoints.conf.cpu().numpy() if (r.keypoints is not None and r.keypoints.conf is not None) else None

            for idx, (box, conf) in enumerate(zip(boxes_xyxy, confs)):
                bw = box[2] - box[0]
                bh = box[3] - box[1]
                # Filter tiny background noise boxes
                if bh < max(28.0, h_img * 0.06) or bw < 14.0:
                    continue
                if kpts_xy is not None and idx < len(kpts_xy):
                    kc = kpts_conf[idx][:, None] if kpts_conf is not None else np.ones((17, 1), dtype=np.float32)
                    kp = np.concatenate([kpts_xy[idx], kc], axis=1)
                else:
                    kp = np.zeros((17, 3), dtype=np.float32)
                persons.append(
                    PersonPose(
                        person_idx=len(persons) + 1,
                        bbox=(float(box[0]), float(box[1]), float(box[2]), float(box[3])),
                        confidence=float(conf),
                        keypoints=kp,
                    )
                )

        person_count = len(persons)
        if person_count < 2:
            # Compute raised limb score even for single person for diagnostic info
            raised = self._compute_raised_limbs(persons) if person_count == 1 else 0.0
            return PoseAnalysisResult(
                person_count=person_count,
                persons=persons,
                raised_limb_score=raised,
                pose_intensity_score=min(0.25, raised * 0.25),
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )

        # Pairwise spatial interaction analysis
        close_pair_count = 0
        max_iou = 0.0
        min_norm_dist = 9.9
        max_intrusion = 0.0
        best_pair: Optional[Tuple[int, int]] = None
        best_pair_score = -1.0

        for i in range(person_count):
            for j in range(i + 1, person_count):
                pa, pb = persons[i], persons[j]
                ba, bb = pa.bbox, pb.bbox
                iou = _box_iou(ba, bb)
                ca = ((ba[0] + ba[2]) * 0.5, (ba[1] + ba[3]) * 0.5)
                cb = ((bb[0] + bb[2]) * 0.5, (bb[1] + bb[3]) * 0.5)
                avg_h = max(1.0, ((ba[3] - ba[1]) + (bb[3] - bb[1])) * 0.5)
                norm_dist = float(np.hypot(ca[0] - cb[0], ca[1] - cb[1]) / avg_h)

                # Limb intrusion: wrists (9,10), elbows (7,8), ankles (15,16) entering other's bbox
                intrusion_hits = 0
                for kp_idx in (7, 8, 9, 10, 15, 16):
                    if pa.keypoints[kp_idx, 2] > 0.30 and _point_in_box(pa.keypoints[kp_idx, 0], pa.keypoints[kp_idx, 1], bb):
                        intrusion_hits += 1
                    if pb.keypoints[kp_idx, 2] > 0.30 and _point_in_box(pb.keypoints[kp_idx, 0], pb.keypoints[kp_idx, 1], ba):
                        intrusion_hits += 1
                intrusion_score = min(1.0, intrusion_hits / 4.0)

                if iou > 0.05 or norm_dist < 0.85:
                    close_pair_count += 1

                max_iou = max(max_iou, iou)
                min_norm_dist = min(min_norm_dist, norm_dist)
                max_intrusion = max(max_intrusion, intrusion_score)

                pair_score = iou * 2.0 + intrusion_score * 1.5 + max(0.0, 1.2 - norm_dist)
                if pair_score > best_pair_score:
                    best_pair_score = pair_score
                    best_pair = (i, j)

        raised_score = self._compute_raised_limbs(persons)

        # Compute merged crop box around closest interacting pair for Stream B zoomed view
        crop_box: Optional[Tuple[int, int, int, int]] = None
        if best_pair is not None:
            ba = persons[best_pair[0]].bbox
            bb = persons[best_pair[1]].bbox
            x1 = min(ba[0], bb[0])
            y1 = min(ba[1], bb[1])
            x2 = max(ba[2], bb[2])
            y2 = max(ba[3], bb[3])
            pad_x = (x2 - x1) * 0.15
            pad_y = (y2 - y1) * 0.15
            cx1 = int(max(0, x1 - pad_x))
            cy1 = int(max(0, y1 - pad_y))
            cx2 = int(min(w_img, x2 + pad_x))
            cy2 = int(min(h_img, y2 + pad_y))
            if (cx2 - cx1) >= 48 and (cy2 - cy1) >= 48:
                crop_box = (cx1, cy1, cx2, cy2)

        proximity_score = float(np.clip(1.0 - (min_norm_dist - 0.30) / 0.90, 0.0, 1.0))
        iou_score = float(np.clip(max_iou / 0.35, 0.0, 1.0))
        pose_intensity = float(
            np.clip(
                0.35 * proximity_score
                + 0.25 * iou_score
                + 0.25 * max_intrusion
                + 0.15 * raised_score,
                0.0,
                1.0,
            )
        )

        return PoseAnalysisResult(
            person_count=person_count,
            persons=persons,
            close_pair_count=close_pair_count,
            max_pair_iou=round(max_iou, 4),
            min_norm_dist=round(min_norm_dist, 4),
            limb_intrusion_score=round(max_intrusion, 4),
            raised_limb_score=round(raised_score, 4),
            pose_intensity_score=round(pose_intensity, 4),
            closest_pair_indices=best_pair,
            interaction_crop_box=crop_box,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    @staticmethod
    def _compute_raised_limbs(persons: List[PersonPose]) -> float:
        max_raised = 0.0
        for p in persons:
            kp = p.keypoints
            score = 0.0
            # Left/right wrist (9, 10) raised near or above shoulder (5, 6)
            for w_idx, s_idx in ((9, 5), (10, 6)):
                if kp[w_idx, 2] > 0.30 and kp[s_idx, 2] > 0.30:
                    bh = max(1.0, p.bbox[3] - p.bbox[1])
                    # y decreases upward
                    delta = (kp[s_idx, 1] - kp[w_idx, 1]) / bh
                    if delta > -0.04:
                        score += 0.45
            # High kick: ankle (15, 16) raised near hip (11, 12)
            for a_idx, h_idx in ((15, 11), (16, 12)):
                if kp[a_idx, 2] > 0.30 and kp[h_idx, 2] > 0.30:
                    bh = max(1.0, p.bbox[3] - p.bbox[1])
                    if (kp[a_idx, 1] - kp[h_idx, 1]) / bh < 0.22:
                        score += 0.55
            max_raised = max(max_raised, min(1.0, score))
        return round(float(max_raised), 4)

    @staticmethod
    def annotate_image(
        image_bgr: np.ndarray,
        pose_result: PoseAnalysisResult,
        is_conflict_prompt: bool,
        privacy_blur: bool = True,
    ) -> np.ndarray:
        """Render anonymous skeleton overlay + optional head privacy blur (zero identity info)."""
        vis = image_bgr.copy()
        h_img, w_img = vis.shape[:2]

        # 1. Privacy blur on head region (strictly non-identifying)
        if privacy_blur:
            for p in pose_result.persons:
                kp = p.keypoints
                head_pts = [kp[k, :2] for k in range(5) if kp[k, 2] > 0.25]
                x1, y1, x2, y2 = p.bbox
                bw, bh = x2 - x1, y2 - y1
                if len(head_pts) >= 2:
                    pts = np.array(head_pts)
                    hx1 = int(max(0, pts[:, 0].min() - bw * 0.16))
                    hy1 = int(max(0, pts[:, 1].min() - bh * 0.08))
                    hx2 = int(min(w_img, pts[:, 0].max() + bw * 0.16))
                    hy2 = int(min(h_img, pts[:, 1].max() + bh * 0.08))
                else:
                    hx1 = int(max(0, x1 + bw * 0.20))
                    hy1 = int(max(0, y1))
                    hx2 = int(min(w_img, x2 - bw * 0.20))
                    hy2 = int(min(h_img, y1 + bh * 0.22))
                if (hx2 - hx1) >= 12 and (hy2 - hy1) >= 12:
                    roi = vis[hy1:hy2, hx1:hx2]
                    ksize = max(15, ((hx2 - hx1) // 3) | 1)
                    vis[hy1:hy2, hx1:hx2] = cv2.GaussianBlur(roi, (ksize, ksize), 0)

        # 2. Draw interaction focus box if conflict prompt triggered
        if is_conflict_prompt and pose_result.interaction_crop_box is not None:
            cx1, cy1, cx2, cy2 = pose_result.interaction_crop_box
            cv2.rectangle(vis, (cx1, cy1), (cx2, cy2), (0, 140, 255), 3)

        # 3. Draw anonymous person boxes & skeletons
        box_color = (0, 110, 255) if is_conflict_prompt else (60, 200, 120)
        limb_color = (0, 200, 255) if is_conflict_prompt else (180, 235, 160)

        for p in pose_result.persons:
            x1, y1, x2, y2 = map(int, p.bbox)
            cv2.rectangle(vis, (x1, y1), (x2, y2), box_color, 2)
            label = f"P{p.person_idx}"
            cv2.putText(
                vis,
                label,
                (x1, max(18, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                box_color,
                2,
                cv2.LINE_AA,
            )
            kp = p.keypoints
            for u, v in SKELETON_EDGES:
                if kp[u, 2] > 0.30 and kp[v, 2] > 0.30:
                    pt1 = (int(kp[u, 0]), int(kp[u, 1]))
                    pt2 = (int(kp[v, 0]), int(kp[v, 1]))
                    cv2.line(vis, pt1, pt2, limb_color, 2, cv2.LINE_AA)
            for k in range(5, 17):  # Body keypoints only (skip facial landmarks)
                if kp[k, 2] > 0.30:
                    cv2.circle(vis, (int(kp[k, 0]), int(kp[k, 1])), 3, (255, 255, 255), -1)

        return vis
