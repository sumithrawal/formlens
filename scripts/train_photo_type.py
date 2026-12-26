"""Photo-type classifier: A CLIP zero-shot vs B CLIP + logistic regression vs C MobileNetV3-small (docs/photo-type.md).

    python -m scripts.train_photo_type --tag synthetic       # data/photos_synthetic/drawn/ (pipeline check)
    python -m scripts.train_photo_type --tag generated       # data/photos_synthetic/gemini/
    python -m scripts.train_photo_type --tag real            # data/photos/{bill,strip,carton,other}/

One data tag per run, never mixed. Split 60/20/20 by group (groups.csv; stratified by label, fixed seed),
manifest in reports/photo_type/. Everything is chosen on validation: logistic-regression C, MobileNet early
stopping, the temperature, the "ask the user" threshold and which method is best. The test split is
scored once, after all of that. The best method (validation macro F1) is exported to
models/photo_type/candidate/ and registered in MLflow as photo-type with alias candidate, never
champion (docs/photo-type.md says what promotion needs). CPU only.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from app.evals.rows import Row, log_rows
from app.evals.stats import N_RESAMPLES, SEED, Rate, bootstrap_rate
from app.purchases import photos as ph
from app.routing import photo_type as pt

LABELS = pt.LABELS
ROOTS = {"real": Path("data/photos"), "synthetic": Path("data/photos_synthetic/drawn"),
         "generated": Path("data/photos_synthetic/gemini")}
OUT = Path("reports/photo_type")
EXPORT = Path("models/photo_type/candidate")
EXPERIMENT = "batchwatch-photo-type"
SPLIT_SEED = 26
ROUTE_PRECISION = 0.95   # the threshold: auto-route only where validation says >= 95% of routed photos are right
PROMPTS = {
    "bill": ["a photo of a pharmacy bill", "a photo of a printed chemist's invoice listing medicines"],
    "strip": ["a photo of a foil blister strip of tablets", "a close-up photo of a medicine blister pack"],
    "carton": ["a photo of a medicine carton box", "a photo of a cardboard box of tablets"],
    "other": ["a photo of a shop or restaurant receipt", "a photo of a page of text", "a photo of a random scene"],
}


@dataclass
class Item:
    photo: str
    label: str
    group: str
    split: str
    sha256: str
    rgb: np.ndarray | None = None


# ---------- data ----------
def split_groups(groups: dict[str, str], seed: int = SPLIT_SEED) -> dict[str, str]:
    """{group: split}: per label, groups shuffled with a fixed seed and cut 60/20/20. A group is one split."""
    out: dict[str, str] = {}
    for lab in sorted(set(groups.values())):
        gs = sorted(g for g, v in groups.items() if v == lab)
        random.Random(f"{seed}:{lab}").shuffle(gs)
        n = len(gs)
        n_tr, n_va = round(n * 0.6), round(n * 0.2)
        for i, g in enumerate(gs):
            out[g] = "train" if i < n_tr else "validation" if i < n_tr + n_va else "test"
    return out


def collect(root: Path, seed: int = SPLIT_SEED) -> list[Item]:
    gfile = root / "groups.csv"
    if not gfile.exists():
        ph.write_groups(root, gfile)
    rows = [r for r in csv.DictReader(gfile.open()) if r["input_type"] in LABELS]
    split = split_groups({r["group"]: r["input_type"] for r in rows}, seed)
    return [Item(r["photo"], r["input_type"], r["group"], split[r["group"]],
                 hashlib.sha256((root / r["photo"]).read_bytes()).hexdigest()) for r in rows]


def write_manifest(items: list[Item], tag: str, out: Path = OUT) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    p = out / f"manifest_{tag}.csv"
    with p.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["photo", "label", "group", "split", "data_tag", "sha256"])
        for it in sorted(items, key=lambda x: x.photo):
            w.writerow([it.photo, it.label, it.group, it.split, tag, it.sha256])
    return p


def load_rgb(path: Path, short: int = 256) -> np.ndarray:
    rgb = pt.decode_rgb(path.read_bytes())
    h, w = rgb.shape[:2]
    s = short / min(h, w)
    return cv2.resize(rgb, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)


# ---------- metrics (units = groups: the shots of one item are not independent) ----------
def macro_f1(y: np.ndarray, p: np.ndarray, k: int = len(LABELS)) -> float:
    f = []
    for c in range(k):
        tp, fp, fn = int(((p == c) & (y == c)).sum()), int(((p == c) & (y != c)).sum()), int(((p != c) & (y == c)).sum())
        if tp + fp + fn:
            f.append(2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f)) if f else 0.0


def group_bootstrap(stat, units: list[np.ndarray], n: int, n_resamples: int = N_RESAMPLES, seed: int = SEED) -> Rate:
    """Percentile bootstrap of stat(index array) resampling whole groups."""
    if not units:
        return Rate(None, None, None, 0, 0)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_resamples):
        pick = rng.integers(0, len(units), len(units))
        boots.append(stat(np.concatenate([units[i] for i in pick])))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return Rate(round(stat(np.concatenate(units)), 4), round(float(lo), 4), round(float(hi), 4), n, len(units))


def pick_threshold(probs: np.ndarray, y: np.ndarray, target: float = ROUTE_PRECISION) -> float:
    """Lowest confidence t at which the photos the router would send on (top class not other, conf >= t) are
    >= target right on validation. 1.01 = never auto-route."""
    pred, conf = probs.argmax(1), probs.max(1)
    other = LABELS.index("other")
    for t in sorted(set(np.round(conf, 4))):
        m = (conf >= t) & (pred != other)
        if m.sum() >= 5 and (pred[m] == y[m]).mean() >= target:
            return float(t)
    return 1.01


def evaluate(logits: np.ndarray, y: np.ndarray, groups: list[str], temperature: float, threshold: float) -> dict:
    p_raw, p_cal = pt.softmax(logits), pt.softmax(logits, temperature)
    pred = p_cal.argmax(1)
    gi: dict[str, list[int]] = {}
    for i, g in enumerate(groups):
        gi.setdefault(g, []).append(i)
    units = [np.array(v) for v in gi.values()]
    n = len(y)
    r: dict = {"n": n, "groups": len(units)}
    r["accuracy"] = group_bootstrap(lambda ix: float((pred[ix] == y[ix]).mean()), units, n)
    r["macro_f1"] = group_bootstrap(lambda ix: macro_f1(y[ix], pred[ix]), units, n)
    for c, lab in enumerate(LABELS):
        num = [float(((pred[u] == c) & (y[u] == c)).sum()) for u in units]
        den = [float((y[u] == c).sum()) for u in units]
        r[f"recall_{lab}"] = bootstrap_rate(num, den)
    r["ece_before"] = group_bootstrap(lambda ix: pt.ece(p_raw[ix], y[ix]), units, n)
    r["ece_after"] = group_bootstrap(lambda ix: pt.ece(p_cal[ix], y[ix]), units, n)
    conf = p_cal.max(1)
    routed = (conf >= threshold) & (pred != LABELS.index("other"))
    r["asked_user"] = bootstrap_rate([float((~routed[u]).sum()) for u in units], [float(len(u)) for u in units])
    r["routed_accuracy"] = bootstrap_rate([float((routed[u] & (pred[u] == y[u])).sum()) for u in units],
                                          [float(routed[u].sum()) for u in units])
    cm = np.zeros((len(LABELS), len(LABELS)), int)
    for a, b in zip(y, pred):
        cm[a, b] += 1
    r["confusion"] = cm.tolist()
    r["_pred"] = pred
    return r


def paired_f1_diff(y: np.ndarray, pa: np.ndarray, pb: np.ndarray, groups: list[str]) -> Rate:
    """macro F1(a) - macro F1(b) on the same test images, the same groups resampled for both (promotion rule 1)."""
    gi: dict[str, list[int]] = {}
    for i, g in enumerate(groups):
        gi.setdefault(g, []).append(i)
    units = [np.array(v) for v in gi.values()]
    return group_bootstrap(lambda ix: macro_f1(y[ix], pa[ix]) - macro_f1(y[ix], pb[ix]), units, len(y))


# ---------- A / B: CLIP ----------
def clip_embed(items: list[Item]):
    from PIL import Image
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer("clip-ViT-B-32", device="cpu")
    return m.encode([Image.fromarray(it.rgb) for it in items], batch_size=16, normalize_embeddings=True), m


def zero_shot_weights(model) -> tuple[np.ndarray, np.ndarray]:
    t = []
    for lab in LABELS:
        e = model.encode(PROMPTS[lab], normalize_embeddings=True).mean(0)
        t.append(e / np.linalg.norm(e))
    return 100.0 * np.stack(t), np.zeros(len(LABELS))          # 100 = CLIP's logit scale


def fit_lr(x_tr, y_tr, x_va, y_va) -> tuple[np.ndarray, np.ndarray, float]:
    from sklearn.linear_model import LogisticRegression
    best = None
    for c in (0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0):
        m = LogisticRegression(C=c, max_iter=5000).fit(x_tr, y_tr)
        lg = m.decision_function(x_va)
        key = (macro_f1(y_va, lg.argmax(1)), -pt.nll(lg, y_va, 1.0))
        if best is None or key > best[0]:
            best = (key, c, m)
    _, c, m = best
    return m.coef_.astype(np.float32), m.intercept_.astype(np.float32), c


# ---------- C: MobileNetV3-small ----------
def train_mobilenet(train: list[Item], val: list[Item], *, epochs: int, patience: int, seed: int = 0,
                    log=print) -> tuple[object, dict]:
    import torch
    import torch.nn as nn
    from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small
    from torchvision.transforms import v2
    torch.manual_seed(seed)
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    net = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1)     # ImageNet features
    net.classifier[3] = nn.Linear(net.classifier[3].in_features, len(LABELS))     # new 4-class head
    aug = v2.Compose([v2.RandomResizedCrop(pt.SIZE, scale=(0.5, 1.0), ratio=(0.6, 1.6), antialias=True),
                      v2.RandomRotation(10), v2.ColorJitter(0.3, 0.3, 0.3, 0.03), v2.RandomGrayscale(0.1),
                      v2.ToDtype(torch.float32, scale=True), v2.Normalize(pt._MEAN.tolist(), pt._STD.tolist())])
    x_tr = [torch.from_numpy(it.rgb).permute(2, 0, 1).contiguous() for it in train]
    y_tr = torch.tensor([LABELS.index(it.label) for it in train])
    x_va = torch.from_numpy(np.stack([pt.to_input(it.rgb) for it in val]))
    y_va = torch.tensor([LABELS.index(it.label) for it in val])
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()
    g = torch.Generator().manual_seed(seed)
    best, bad, hist = (float("inf"), None, -1), 0, []
    for ep in range(epochs):
        net.train()
        t0 = time.perf_counter()
        for idx in torch.randperm(len(x_tr), generator=g).split(16):
            xb = torch.stack([aug(x_tr[i]) for i in idx.tolist()])               # augmentation: training only
            opt.zero_grad()
            loss = loss_fn(net(xb), y_tr[idx])
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            lg = torch.cat([net(b) for b in x_va.split(32)])
            vloss = float(loss_fn(lg, y_va))
            vf1 = macro_f1(y_va.numpy(), lg.argmax(1).numpy())
        hist.append({"epoch": ep + 1, "val_loss": round(vloss, 4), "val_macro_f1": round(vf1, 4),
                     "s": round(time.perf_counter() - t0, 1)})
        log(f"  C epoch {ep + 1}: val loss {vloss:.4f}, val macro F1 {vf1:.3f} ({hist[-1]['s']} s)")
        if vloss < best[0] - 1e-4:
            best, bad = (vloss, {k: v.clone() for k, v in net.state_dict().items()}, ep + 1), 0
        else:
            bad += 1
            if bad >= patience:                                                   # early stopping on validation
                break
    net.load_state_dict(best[1])
    net.eval()
    return net, {"best_epoch": best[2], "epochs_run": len(hist), "history": hist}


def torch_logits(net, items: list[Item]) -> np.ndarray:
    import torch
    with torch.no_grad():
        x = torch.from_numpy(np.stack([pt.to_input(it.rgb) for it in items]))
        return torch.cat([net(b) for b in x.split(32)]).numpy()


# ---------- export, latency, size ----------
def export(method: str, out: Path, meta: dict, *, net=None, w=None, b=None) -> Path:
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    if net is not None:
        import torch
        torch.save(net.state_dict(), out / "weights.pt")
    else:
        np.savez(out / "clip.npz", w=w, b=b)
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    return out


def dir_mb(p: Path) -> float:
    return round(sum(f.stat().st_size for f in Path(p).rglob("*") if f.is_file()) / 1e6, 2)


def clip_mb() -> float:
    hub = Path(os.getenv("HF_HOME", Path.home() / ".cache/huggingface")) / "hub/models--sentence-transformers--clip-ViT-B-32"
    return round(sum(f.stat().st_size for f in (hub / "blobs").glob("*")) / 1e6, 1) if hub.exists() else float("nan")


def latency(model_dir: Path, root: Path, items: list[Item]) -> dict:
    """Single-image CPU latency of the exported model through the API path (bytes -> decode -> label)."""
    m = pt.PhotoTypeModel.from_dir(model_dir)
    data = [(root / it.photo).read_bytes() for it in items]
    m.predict(data[0])                                                            # warm-up
    ms = [m.predict(d).latency_ms for d in data]
    return {"p50_ms": round(float(np.percentile(ms, 50)), 1), "p90_ms": round(float(np.percentile(ms, 90)), 1),
            "n": len(ms)}


# ---------- registry ----------
def register(model_dir: Path, tag: str, method: str, metrics: dict) -> int | None:
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    import mlflow
    import mlflow.pyfunc

    class PhotoType(mlflow.pyfunc.PythonModel):
        def load_context(self, context):
            self.m = pt.PhotoTypeModel.from_dir(Path(context.artifacts["model_dir"]))

        def predict(self, context, model_input, params=None):
            return [self.m.predict(b).label for b in model_input]

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=f"register {method} [{tag}]"):
        mlflow.set_tags({"level": "register", "data_tag": tag, "method": method})
        mlflow.log_metrics({k: v for k, v in metrics.items() if isinstance(v, (int, float))})
        info = mlflow.pyfunc.log_model(name="photo_type", python_model=PhotoType(),
                                       artifacts={"model_dir": str(model_dir)}, registered_model_name="photo-type")
    client = mlflow.MlflowClient()
    version = int(info.registered_model_version)
    client.set_registered_model_alias("photo-type", "candidate", version)         # NOT champion
    client.set_model_version_tag("photo-type", str(version), "data_tag", tag)
    client.set_model_version_tag("photo-type", str(version), "method", method)
    return version


# ---------- report ----------
METHODS = {"A": "CLIP zero-shot", "B": "CLIP + logistic regression", "C": "MobileNetV3-small fine-tuned"}


def markdown(res: dict) -> str:
    tag = res["data_tag"]
    L = [f"## Photo type: A / B / C on the **{tag}** test split (n = {res['test_n']} images, "
         f"{res['test_groups']} groups; manifest `{res['manifest']}`)", "",
         "| method | macro F1 | accuracy | " + " | ".join(f"recall {x}" for x in LABELS) +
         " | ECE before | ECE after (T) | asked the user | routed right | p50 / p90 ms | size MB |",
         "|---|" + "---|" * (8 + len(LABELS) - 1) + "---|"]
    for k, m in res["methods"].items():
        t = m["test"]
        L.append(f"| {k} {METHODS[k]}{' **(candidate)**' if k == res['best'] else ''} | {t['macro_f1'].fmt()} | "
                 f"{t['accuracy'].fmt()} | " + " | ".join(t[f"recall_{x}"].fmt() for x in LABELS) +
                 f" | {t['ece_before'].fmt()} | {t['ece_after'].fmt()} (T={m['temperature']:.2f}) | "
                 f"{t['asked_user'].fmt()} | {t['routed_accuracy'].fmt()} | "
                 f"{m['latency']['p50_ms']} / {m['latency']['p90_ms']} (n={m['latency']['n']}) | {m['size']} |")
    L += ["", f"Data tag **{tag}** on every number; 95% bootstrap intervals over groups ({N_RESAMPLES} resamples, "
          f"seed {SEED}), n = images. Chosen on validation (n = {res['val_n']}): temperature, threshold "
          f"(routed photos >= {ROUTE_PRECISION:.0%} right), B's C, C's epoch, and the candidate "
          "(validation macro F1).", ""]
    if res.get("vs_B"):
        L += ["Paired test macro-F1 difference vs B (promotion rule 1 needs >= +0.03 and the interval above 0): "
              + "; ".join(f"{k} - B = {d.fmt()}" for k, d in res["vs_B"].items()), ""]
    for k, m in res["methods"].items():
        L += [f"**{k} confusion matrix (test; rows = truth, columns = guess; {', '.join(LABELS)})**", "",
              "| truth \\ guess | " + " | ".join(LABELS) + " |", "|---|" + "---:|" * len(LABELS)]
        L += [f"| {LABELS[i]} | " + " | ".join(str(v) for v in row) + " |" for i, row in enumerate(m["test"]["confusion"])]
        L += ["", f"Validation macro F1 {m['val_macro_f1']:.3f}; threshold {m['threshold']:.3f}; {m.get('note', '')}", ""]
    return "\n".join(L)


def rows_for(res: dict) -> list[Row]:
    out = []
    for k, m in res["methods"].items():
        t = m["test"]
        rates = {"macro_f1": t["macro_f1"], "accuracy": t["accuracy"], **{f"recall_{x}": t[f"recall_{x}"] for x in LABELS},
                 "ece_before": t["ece_before"], "ece_after": t["ece_after"], "asked_user": t["asked_user"]}
        params = {"method": f"{k} {METHODS[k]}", "temperature": m["temperature"], "threshold": m["threshold"],
                  "p50_ms": m["latency"]["p50_ms"], "p90_ms": m["latency"]["p90_ms"], "size_mb": m["size"]}
        out.append(Row(f"photo-type: {k}", res["data_tag"], "test", rates, cost_inr=0.0,
                       latency_s=m["latency"]["p50_ms"] / 1000, params=params))
        if k == res["best"]:
            out.append(Row("photo-type", res["data_tag"], "test", rates, cost_inr=0.0,
                           latency_s=m["latency"]["p50_ms"] / 1000, params=params,
                           note=f"candidate {k} {METHODS[k]}; registry photo-type@candidate"))
    return out


def jsonable(v):
    if isinstance(v, Rate):
        return {"value": v.value, "lo": v.lo, "hi": v.hi, "n": v.n, "units": v.units}
    if isinstance(v, dict):
        return {k: jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [jsonable(x) for x in v]
    return v


def run(tag: str, root: Path, *, epochs: int, patience: int, methods: str, log=print) -> dict:
    items = collect(root)
    if not items:
        raise SystemExit(f"no photos under {root}/{{{','.join(LABELS)}}}/")
    manifest = write_manifest(items, tag)
    for it in items:
        it.rgb = load_rgb(root / it.photo)
    sp = {s: [it for it in items if it.split == s] for s in ("train", "validation", "test")}
    y = {s: np.array([LABELS.index(it.label) for it in v]) for s, v in sp.items()}
    log(f"{tag}: {len(items)} images; " + ", ".join(f"{s} {len(v)}" for s, v in sp.items()))
    res = {"data_tag": tag, "manifest": str(manifest), "test_n": len(sp["test"]), "val_n": len(sp["validation"]),
           "test_groups": len({it.group for it in sp["test"]}), "methods": {}}
    tmp = OUT / f"models_{tag}"
    logits: dict[str, dict[str, np.ndarray]] = {}
    exports: dict[str, Path] = {}
    if "A" in methods or "B" in methods:
        log("CLIP embeddings ...")
        emb, clip = clip_embed(items)
        e = {s: emb[[i for i, it in enumerate(items) if it.split == s]] for s in sp}
        if "A" in methods:
            w, b = zero_shot_weights(clip)
            logits["A"] = {s: e[s] @ w.T + b for s in sp}
            exports["A"] = ("clip_zeroshot", {"w": w, "b": b}, "prompts: " + json.dumps(PROMPTS))
        if "B" in methods:
            w, b, c = fit_lr(e["train"], y["train"], e["validation"], y["validation"])
            logits["B"] = {s: e[s] @ w.T + b for s in sp}
            exports["B"] = ("clip_lr", {"w": w, "b": b}, f"logistic regression C={c} (chosen on validation)")
    if "C" in methods:
        log("MobileNetV3-small ...")
        net, info = train_mobilenet(sp["train"], sp["validation"], epochs=epochs, patience=patience, log=log)
        logits["C"] = {s: torch_logits(net, sp[s]) for s in sp}
        exports["C"] = ("torch", {"net": net}, f"best epoch {info['best_epoch']} of {info['epochs_run']} "
                                               f"(early stopping on validation loss, patience {patience})")
        res["c_history"] = info["history"]
    for k, lg in logits.items():
        kind, w, note = exports[k]
        # Temperature on validation. With no validation error, log loss keeps falling as T -> 0 (any T "fits"),
        # so there is nothing to calibrate on: keep T = 1 and say so.
        separable = bool((lg["validation"].argmax(1) == y["validation"]).all())
        T = 1.0 if separable else pt.fit_temperature(lg["validation"], y["validation"])
        if separable:
            note += "; validation had no errors, so T kept at 1 (nothing to calibrate on)"
        thr = pick_threshold(pt.softmax(lg["validation"], T), y["validation"])     # threshold on validation
        meta = {"kind": kind, "labels": list(LABELS), "temperature": round(T, 4), "threshold": round(thr, 4),
                "data_tag": tag, "method": f"{k} {METHODS[k]}", "trained": time.strftime("%Y-%m-%d"),
                **({"arch": "mobilenet_v3_small"} if kind == "torch" else {}), "note": note}
        d = export(k, tmp / k, meta, **w)
        size = dir_mb(d) if kind == "torch" else f"{dir_mb(d)} + CLIP {clip_mb()}"
        res["methods"][k] = {"temperature": T, "threshold": thr, "note": note, "size": size,
                             "val_macro_f1": macro_f1(y["validation"], lg["validation"].argmax(1)),
                             "test": evaluate(lg["test"], y["test"], [it.group for it in sp["test"]], T, thr),  # once
                             "latency": latency(d, root, sp["test"]), "dir": str(d)}
        log(f"{k}: val macro F1 {res['methods'][k]['val_macro_f1']:.3f}, T {T:.2f}, threshold {thr:.3f}")
    res["best"] = max(res["methods"], key=lambda k: (res["methods"][k]["val_macro_f1"], k == "C"))
    if "B" in res["methods"]:
        tg = [it.group for it in sp["test"]]
        res["vs_B"] = {k: paired_f1_diff(y["test"], m["test"]["_pred"], res["methods"]["B"]["test"]["_pred"], tg)
                       for k, m in res["methods"].items() if k != "B"}
    for m in res["methods"].values():
        m["test"].pop("_pred")
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", choices=list(ROOTS), default="synthetic")
    ap.add_argument("--root", type=Path, help="override the photo folder for the tag")
    ap.add_argument("--methods", default="ABC")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--no-mlflow", action="store_true")
    ap.add_argument("--no-register", action="store_true")
    a = ap.parse_args()
    root = a.root or ROOTS[a.tag]
    res = run(a.tag, root, epochs=a.epochs, patience=a.patience, methods=a.methods)
    best = res["methods"][res["best"]]
    if EXPORT.exists():
        shutil.rmtree(EXPORT)
    shutil.copytree(best["dir"], EXPORT)
    if not (a.no_mlflow or a.no_register):
        res["registry_version"] = register(EXPORT, a.tag, res["best"], {
            "test_macro_f1": best["test"]["macro_f1"].value, "val_macro_f1": best["val_macro_f1"]})
        meta = json.loads((EXPORT / "meta.json").read_text())
        meta["registry"] = f"photo-type v{res['registry_version']} @candidate"
        (EXPORT / "meta.json").write_text(json.dumps(meta, indent=2))
    md = markdown(res)
    (OUT / f"photo_type_{a.tag}.md").write_text(md)
    (OUT / f"photo_type_{a.tag}.json").write_text(json.dumps(jsonable(res), indent=2))
    log_rows(EXPERIMENT, "train_photo_type", rows_for(res), {"data_tag": a.tag, "best": res["best"]},
             enabled=not a.no_mlflow, artifacts=(OUT / f"photo_type_{a.tag}.md",))
    print(md)
    print(f"\ncandidate {res['best']} exported to {EXPORT}"
          + (f", registered photo-type v{res['registry_version']} @candidate" if res.get("registry_version") else ""))


if __name__ == "__main__":
    main()
