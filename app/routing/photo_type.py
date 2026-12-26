"""Photo type (bill / strip / carton / other) in front of the purchase pipeline (docs/photo-type.md).

Modes, decided by which exported model exists under PHOTO_TYPE_DIR (default models/photo_type/):
  champion/   the classifier routes: a confident bill/strip/carton goes to that reader; "other", low
              confidence, or a confident guess that contradicts the type the user declared ->
              needs_user_label (the app asks; nothing is read or stored).
  candidate/  SHADOW MODE: the type the user declared at upload wins, always. The classifier's guess is
              only logged (in the purchase's preprocess_steps and the response), so its real-world
              accuracy can be measured before it is allowed to decide anything.
  neither     no classifier: the declared type wins, and the log says so.
A model directory holds meta.json (kind, labels, temperature, threshold, data tag, registry version)
plus weights: weights.pt (kind torch: MobileNetV3-small, or the tiny test model) or clip.npz (kinds
clip_lr / clip_zeroshot, which need sentence-transformers' CLIP, requirements-stage-a.txt). MLflow
(experiment batchwatch-photo-type, registered model photo-type) is the record; the API reads these
files, so the container needs no MLflow.
"""
from __future__ import annotations

import functools
import json
import logging
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

LABELS = ("bill", "strip", "carton", "other")
READABLE = ("bill", "strip", "carton")
ROOT = Path(os.getenv("PHOTO_TYPE_DIR", "models/photo_type"))
SIZE = 224
_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)
log = logging.getLogger("formlens.photo_type")


class ClassifierUnavailable(RuntimeError):
    """The model's runtime (torch, or CLIP for the clip kinds) is not installed, or its files are missing."""


# ---------- image -> tensor (OpenCV, ch 35) ----------
def decode_rgb(data: bytes) -> np.ndarray:
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("not an image")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def to_input(rgb: np.ndarray, size: int = SIZE) -> np.ndarray:
    """Resize the short side to size*256/224, centre-crop size x size, ImageNet-normalise -> (3, size, size)."""
    h, w = rgb.shape[:2]
    s = round(size * 256 / 224) / min(h, w)
    rgb = cv2.resize(rgb, (max(size, round(w * s)), max(size, round(h * s))), interpolation=cv2.INTER_AREA)
    h, w = rgb.shape[:2]
    y, x = (h - size) // 2, (w - size) // 2
    x01 = rgb[y:y + size, x:x + size].astype(np.float32) / 255.0
    return ((x01 - _MEAN) / _STD).transpose(2, 0, 1).copy()


# ---------- calibration ----------
def softmax(z: np.ndarray, t: float = 1.0) -> np.ndarray:
    z = np.asarray(z, np.float64) / t
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def nll(logits: np.ndarray, y: np.ndarray, t: float) -> float:
    p = softmax(logits, t)
    return float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean())


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """Temperature scaling: the single T > 0 that minimises validation NLL (grid in log space, then refined).
    It changes confidence, never the predicted class."""
    grid = np.exp(np.linspace(np.log(0.05), np.log(50), 400))
    t = float(grid[np.argmin([nll(logits, y, g) for g in grid])])
    fine = np.linspace(t * 0.9, t * 1.1, 101)
    return float(fine[np.argmin([nll(logits, y, g) for g in fine])])


def ece(probs: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error on the top class: |accuracy - confidence| averaged over 10 equal-width bins."""
    conf, pred = probs.max(axis=1), probs.argmax(axis=1)
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(total)


# ---------- models ----------
def build_net(arch: str, n_classes: int = len(LABELS)):
    """The torch network, never with downloaded weights here (training loads ImageNet weights itself)."""
    try:
        import torch.nn as nn
    except ImportError as e:  # pragma: no cover - torch is in CI and the image
        raise ClassifierUnavailable("torch is not installed (requirements-torch.txt)") from e
    if arch == "mobilenet_v3_small":
        from torchvision.models import mobilenet_v3_small
        net = mobilenet_v3_small(weights=None)
        net.classifier[3] = nn.Linear(net.classifier[3].in_features, n_classes)
        return net
    if arch == "tiny":      # the test fixture: two convolutions, a few KB
        return nn.Sequential(nn.Conv2d(3, 8, 5, stride=4), nn.ReLU(), nn.Conv2d(8, 16, 3, stride=2), nn.ReLU(),
                             nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(16, n_classes))
    raise ValueError(f"unknown arch {arch!r}")


@dataclass
class Prediction:
    label: str
    confidence: float
    probs: dict[str, float]
    latency_ms: float


class PhotoTypeModel:
    def __init__(self, meta: dict[str, Any], logits_fn) -> None:
        self.meta, self._logits = meta, logits_fn
        self.labels = tuple(meta["labels"])
        self.temperature = float(meta.get("temperature", 1.0))
        self.threshold = float(meta.get("threshold", 1.0))

    @classmethod
    def from_dir(cls, path: Path) -> PhotoTypeModel:
        meta_path = Path(path) / "meta.json"
        if not meta_path.exists():
            raise ClassifierUnavailable(f"no {meta_path}")
        meta = json.loads(meta_path.read_text())
        kind = meta["kind"]
        if kind == "torch":
            import torch
            net = build_net(meta["arch"], len(meta["labels"]))
            net.load_state_dict(torch.load(Path(path) / "weights.pt", map_location="cpu", weights_only=True))
            net.eval()

            def logits(rgb: np.ndarray) -> np.ndarray:
                with torch.no_grad():
                    return net(torch.from_numpy(to_input(rgb))[None]).numpy()[0]
            return cls(meta, logits)
        if kind in ("clip_lr", "clip_zeroshot"):
            z = np.load(Path(path) / "clip.npz")
            enc = clip_encoder()
            w, b = z["w"], z["b"]

            def logits(rgb: np.ndarray) -> np.ndarray:
                return enc(rgb) @ w.T + b
            return cls(meta, logits)
        raise ClassifierUnavailable(f"unknown model kind {kind!r}")

    def logits(self, rgb: np.ndarray) -> np.ndarray:
        return np.asarray(self._logits(rgb), np.float64)

    def predict(self, data: bytes) -> Prediction:
        t0 = time.perf_counter()
        p = softmax(self.logits(decode_rgb(data)), self.temperature)
        i = int(p.argmax())
        return Prediction(self.labels[i], float(p[i]), {k: round(float(v), 4) for k, v in zip(self.labels, p)},
                          round((time.perf_counter() - t0) * 1000, 1))


@functools.lru_cache(maxsize=1)
def clip_encoder():
    """CLIP ViT-B/32 image embeddings (unit length), the model Stage A already uses."""
    try:
        from PIL import Image
        from sentence_transformers import SentenceTransformer
    except ImportError as e:
        raise ClassifierUnavailable("CLIP needs sentence-transformers (requirements-stage-a.txt)") from e
    model = SentenceTransformer("clip-ViT-B-32", device="cpu")
    return lambda rgb: model.encode([Image.fromarray(rgb)], normalize_embeddings=True)[0]


# ---------- routing ----------
@dataclass
class Decision:
    status: str                    # "routed" | "needs_user_label"
    input_type: str | None         # the reader to use (None when the user must say)
    mode: str                      # "shadow" | "champion" | "none"
    declared: str | None
    guess: str | None = None
    confidence: float | None = None
    reason: str = ""
    probs: dict[str, float] = field(default_factory=dict)

    def step(self) -> str:
        g = f"guess {self.guess} {self.confidence:.2f}" if self.guess else "no guess"
        return f"photo_type {self.mode}: {g}; declared {self.declared}; {self.status} -> {self.input_type} ({self.reason})"

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def route(declared: str | None, pred: Prediction | None, *, mode: str, threshold: float) -> Decision:
    """The routing rule (module docstring). Pure: no model, no I/O."""
    g = {"guess": pred.label, "confidence": round(pred.confidence, 4), "probs": pred.probs} if pred else {}
    if mode != "champion":
        if declared is None:
            return Decision("needs_user_label", None, mode, None, reason="no declared type and no champion model", **g)
        why = "shadow mode: the declared type wins" if pred else "no classifier: the declared type wins"
        return Decision("routed", declared, mode, declared, reason=why, **g)
    if pred is None:
        raise ValueError("champion mode needs a prediction")
    if pred.label == "other":
        return Decision("needs_user_label", None, mode, declared, reason="looks like something other than a "
                        "bill, strip or carton", **g)
    if pred.confidence < threshold:
        return Decision("needs_user_label", None, mode, declared,
                        reason=f"confidence {pred.confidence:.2f} below {threshold:.2f}", **g)
    if declared is not None and declared != pred.label:
        return Decision("needs_user_label", None, mode, declared,
                        reason=f"you said {declared}; it looks like a {pred.label}", **g)
    return Decision("routed", pred.label, mode, declared, reason="confident classifier", **g)


_cache: dict[str, Any] = {}


def load(root: Path | None = None) -> tuple[PhotoTypeModel | None, str]:
    """(model, mode): champion if exported, else candidate in shadow mode, else (None, "none"). Never raises:
    a missing or broken classifier must not stop uploads (the declared type still works)."""
    root = Path(root or ROOT)
    key = str(root)
    if key in _cache:
        return _cache[key]
    out: tuple[PhotoTypeModel | None, str] = (None, "none")
    for alias, mode in (("champion", "champion"), ("candidate", "shadow")):
        try:
            out = (PhotoTypeModel.from_dir(root / alias), mode)
            break
        except ClassifierUnavailable as e:
            log.info("photo-type %s not loaded: %s", alias, e)
        except Exception as e:  # noqa: BLE001
            log.warning("photo-type %s failed to load: %s", alias, e)
    _cache[key] = out
    return out


def classify(data: bytes, declared: str | None, root: Path | None = None) -> Decision:
    model, mode = load(root)
    pred = None
    if model is not None:
        try:
            pred = model.predict(data)
        except Exception as e:  # noqa: BLE001
            log.warning("photo-type prediction failed: %s", e)
            if mode == "champion":
                return Decision("needs_user_label", None, mode, declared, reason=f"classifier failed: {e}")
    d = route(declared, pred, mode=mode, threshold=model.threshold if model else 1.0)
    log.info("%s", d.step())
    return d
