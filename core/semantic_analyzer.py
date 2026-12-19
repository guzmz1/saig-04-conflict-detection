"""Stream B: Local Offline Semantic Action & Scene Discriminator (OpenCLIP ViT-B-32).

Distinguishes violent physical conflicts from hard negatives:
- conflict (激烈肢体冲突)
- playful (打闹嬉戏)
- hugging (拥抱问候)
- dancing (跳舞排练)
- performance (舞台/武术表演)
- normal (正常活动)

Runs 100% locally offline from saved state_dict + precomputed text embeddings.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
import open_clip

# Force offline mode at import/runtime
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

CATEGORY_LABELS_ZH: Dict[str, str] = {
    "conflict": "疑似激烈肢体冲突",
    "playful": "打闹嬉戏（非冲突）",
    "hugging": "拥抱问候（非冲突）",
    "dancing": "跳舞排练（非冲突）",
    "performance": "舞台/武术表演（非冲突）",
    "normal": "正常活动（非冲突）",
}

CATEGORY_PROMPTS: Dict[str, List[str]] = {
    "conflict": [
        "two people fighting violently, punching, kicking, or striking each other",
        "a physical fight and brawl between people swinging fists or shoving aggressively",
        "people grappling, wrestling, or tackling each other aggressively in physical combat",
        "heated violent physical altercation and struggle between adults",
        "people brawling and clashing violently in close physical contact",
        "two fighters locked in intense physical combat, striking or pinning each other down",
    ],
    "playful": [
        "happy friends laughing and playfully roughhousing or having a pillow fight",
        "smiling young friends playfully nudging, poking, and teasing each other",
        "cheerful people messing around playfully with big smiles and laughter",
        "friendly playful horseplay and joking between smiling friends",
        "people laughing happily while playfully playing together",
    ],
    "hugging": [
        "two people hugging each other warmly and affectionately",
        "friends or family members sharing a warm welcoming embrace and hug",
        "people wrapping their arms around each other in a gentle loving hug",
        "a happy affectionate group hug between smiling people",
        "two people embracing warmly in greeting or comfort",
    ],
    "dancing": [
        "people dancing together in a rhythmic street dance or hip-hop choreography",
        "a couple dancing salsa, tango, or ballroom dance gracefully together",
        "dancers practicing synchronized modern dance moves or breakdancing",
        "people doing energetic group dancing or square dancing in public",
        "street dancers performing dance moves while spectators watch happily",
    ],
    "performance": [
        "performers in traditional costumes demonstrating solo or synchronized wushu forms on a stage",
        "stage actors in theatrical costumes performing a drama show under stage spotlights",
        "cultural festival performers on a stage with banners and audience",
        "cosplayers in colorful costumes posing for photos at a convention",
        "choreographed ceremonial martial arts exhibition in matching uniforms",
    ],
    "normal": [
        "pedestrians walking calmly and peacefully on a street or sidewalk",
        "people standing and talking calmly together in everyday life",
        "ordinary peaceful crowd of people walking or waiting in a public place",
        "calm everyday street scene with people walking normally without conflict",
        "people sitting or standing relaxed and peacefully outdoors",
    ],
}

CATEGORIES = list(CATEGORY_PROMPTS.keys())


@dataclass
class SemanticAnalysisResult:
    probs: Dict[str, float]
    full_probs: Dict[str, float]
    crop_probs: Optional[Dict[str, float]]
    top_category: str
    top_category_zh: str
    conflict_prob: float
    hard_negative_max_prob: float
    hard_negative_top: str
    elapsed_ms: float


class SemanticAnalyzer:
    """Offline OpenCLIP ViT-B-32 semantic action discriminator."""

    def __init__(self, weights_path: str | Path, temperature: float = 32.0):
        self.weights_path = Path(weights_path)
        if not self.weights_path.exists():
            raise FileNotFoundError(f"Local OpenCLIP weights not found: {self.weights_path}")
        self.temperature = temperature
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Build model architecture offline (pretrained=None -> zero network calls)
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            "ViT-B-32",
            pretrained=None,
        )
        state = torch.load(str(self.weights_path), map_location="cpu", weights_only=True)
        self.model.load_state_dict(state)
        self.model.to(self.device)
        self.model.eval()

        # Precompute & cache category prototype text embeddings locally
        self.text_features = self._load_or_build_text_features()

    def _load_or_build_text_features(self) -> torch.Tensor:
        cache_file = self.weights_path.parent / "category_text_embeddings_v1.pt"
        if cache_file.exists():
            feats = torch.load(str(cache_file), map_location=self.device, weights_only=True)
            if feats.shape[0] == len(CATEGORIES):
                return feats

        tokenizer = open_clip.get_tokenizer("ViT-B-32")
        cat_embeds = []
        with torch.no_grad():
            for cat in CATEGORIES:
                tokens = tokenizer(CATEGORY_PROMPTS[cat]).to(self.device)
                emb = self.model.encode_text(tokens)
                emb = emb / emb.norm(dim=-1, keepdim=True)
                proto = emb.mean(dim=0)
                proto = proto / proto.norm(dim=-1, keepdim=True)
                cat_embeds.append(proto)
        feats = torch.stack(cat_embeds, dim=0)  # (C, D)
        torch.save(feats.cpu(), str(cache_file))
        return feats

    def _logits_to_probs(self, img_feat: torch.Tensor) -> Dict[str, float]:
        sim = (img_feat @ self.text_features.T) * self.temperature
        probs = torch.softmax(sim, dim=-1).cpu().numpy()
        return {cat: float(probs[i]) for i, cat in enumerate(CATEGORIES)}

    def analyze(
        self,
        image_bgr: np.ndarray,
        interaction_crop_box: Optional[Tuple[int, int, int, int]] = None,
    ) -> SemanticAnalysisResult:
        t0 = time.perf_counter()
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        full_pil = Image.fromarray(rgb)

        tensors = [self.preprocess(full_pil)]
        has_crop = False
        if interaction_crop_box is not None:
            x1, y1, x2, y2 = interaction_crop_box
            crop_rgb = rgb[y1:y2, x1:x2]
            if crop_rgb.size > 0 and crop_rgb.shape[0] >= 32 and crop_rgb.shape[1] >= 32:
                tensors.append(self.preprocess(Image.fromarray(crop_rgb)))
                has_crop = True

        batch = torch.stack(tensors, dim=0).to(self.device)
        with torch.no_grad():
            img_feats = self.model.encode_image(batch)
            img_feats = img_feats / img_feats.norm(dim=-1, keepdim=True)

        full_probs = self._logits_to_probs(img_feats[0])
        crop_probs: Optional[Dict[str, float]] = None

        if has_crop:
            crop_probs = self._logits_to_probs(img_feats[1])
            # Global context (60%) + local interacting-pair focus (40%)
            probs = {
                cat: round(0.60 * full_probs[cat] + 0.40 * crop_probs[cat], 4)
                for cat in CATEGORIES
            }
        else:
            probs = {cat: round(full_probs[cat], 4) for cat in CATEGORIES}

        top_cat = max(probs, key=probs.get)
        hard_neg_cats = ["playful", "hugging", "dancing", "performance"]
        hard_neg_top = max(hard_neg_cats, key=lambda c: probs[c])
        hard_neg_max = probs[hard_neg_top]

        return SemanticAnalysisResult(
            probs=probs,
            full_probs={k: round(v, 4) for k, v in full_probs.items()},
            crop_probs={k: round(v, 4) for k, v in crop_probs.items()} if crop_probs else None,
            top_category=top_cat,
            top_category_zh=CATEGORY_LABELS_ZH[top_cat],
            conflict_prob=probs["conflict"],
            hard_negative_max_prob=hard_neg_max,
            hard_negative_top=hard_neg_top,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )
