import pickle
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as T
from PIL import Image


class EmbeddingExtractor:
    _TRANSFORM = T.Compose([
        T.Resize((256, 128)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    def __init__(self, device="cpu"):
        self.device = torch.device(device)
        backbone = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        self.model = nn.Sequential(*list(backbone.children())[:-1])
        self.model.to(self.device).eval()

    @torch.no_grad()
    def extract(self, crop_bgr: np.ndarray):
        if crop_bgr is None or crop_bgr.size == 0:
            return None
        img = Image.fromarray(crop_bgr[..., ::-1])
        t = self._TRANSFORM(img).unsqueeze(0).to(self.device)
        feat = self.model(t).squeeze().cpu().numpy()
        norm = np.linalg.norm(feat)
        return feat / norm if norm > 1e-6 else feat


class ReIDManager:
    def __init__(self, gallery_dir: str, threshold: float = 0.72, device="cpu"):
        self.gallery_dir = Path(gallery_dir)
        self.gallery_dir.mkdir(parents=True, exist_ok=True)
        self.threshold = threshold
        self.extractor = EmbeddingExtractor(device)
        self.gallery: dict = {}
        self._load()
        self.track_to_global: dict[int, str] = {}
        self._buffer: dict[int, list] = {}
        self._next_id = max((int(k[1:]) for k in self.gallery), default=0) + 1

    def _path(self):
        return self.gallery_dir / "gallery.pkl"

    def _load(self):
        p = self._path()
        if p.exists():
            with open(p, "rb") as f:
                self.gallery = pickle.load(f)
            print(f"[ReID] Loaded {len(self.gallery)} persons from gallery.")

    def _save(self):
        with open(self._path(), "wb") as f:
            pickle.dump(self.gallery, f)

    def _new_id(self):
        gid = f"P{self._next_id:04d}"
        self._next_id += 1
        return gid

    def _best_match(self, emb):
        best_id, best_sim = None, -1.0
        for gid, entry in self.gallery.items():
            sim = float(np.dot(emb, entry["embedding"]))
            if sim > best_sim:
                best_sim, best_id = sim, gid
        return best_id, best_sim

    def update(self, track_id: int, crop_bgr: np.ndarray, min_crops: int = 5):
        emb = self.extractor.extract(crop_bgr)
        if emb is None:
            return self.track_to_global.get(track_id)

        if track_id in self.track_to_global:
            gid = self.track_to_global[track_id]
            e = self.gallery[gid]
            n = e["crops_seen"]
            e["embedding"] = (e["embedding"] * n + emb) / (n + 1)
            e["crops_seen"] = n + 1
            return gid

        self._buffer.setdefault(track_id, []).append(emb)
        if len(self._buffer[track_id]) < min_crops:
            return None

        mean_emb = np.mean(self._buffer[track_id], axis=0)
        mean_emb /= (np.linalg.norm(mean_emb) or 1)

        best_id, best_sim = self._best_match(mean_emb)
        if best_id and best_sim >= self.threshold:
            gid = best_id
            e = self.gallery[gid]
            n = e["crops_seen"]
            e["embedding"] = (e["embedding"] * n + mean_emb) / (n + 1)
            e["crops_seen"] = n + 1
        else:
            gid = self._new_id()
            self.gallery[gid] = {"embedding": mean_emb, "crops_seen": len(self._buffer[track_id])}

        self.track_to_global[track_id] = gid
        del self._buffer[track_id]
        self._save()
        return gid

    def get_global_id(self, track_id: int):
        return self.track_to_global.get(track_id)

    def forget_track(self, track_id: int):
        self.track_to_global.pop(track_id, None)
        self._buffer.pop(track_id, None)
