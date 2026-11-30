"""Per-Gleason-pattern detection on the test patches.

The models are trained on a binary tumour mask (patterns 3, 4 and 5 merged),
but the label maps keep the pathologists' original classes. After the single
test-set evaluation of a fold, `per_grade_counts` runs the trained model over
the same test patches once more and records, for every core and every label
value, how many pixels carry that value and how many of them the model calls
tumour. From these counts:

    detection rate of pattern g = predicted-tumour pixels of g / pixels of g

and, for benign tissue (value 1), the same ratio is the false-positive rate.
The counts are written to `per_grade.json` beside `fold_result.json`.
"""
from __future__ import annotations

import json
import os

import numpy as np
from PIL import Image

PER_GRADE_FILE = "per_grade.json"


def _raw_label(core) -> np.ndarray:
    lbl = np.array(Image.open(core.label_path))
    return lbl[..., 0] if lbl.ndim == 3 else lbl


def raw_grade_patch(ds, i: int, cache: dict) -> np.ndarray:
    """The un-binarised label patch matching patch `i` of an evaluation dataset."""
    ci, pi = ds.index[i]
    if ci not in cache:
        cache.clear()
        core = ds.cores[ci]
        raw = _raw_label(core)
        with Image.open(core.image_path) as im:
            w, h = im.size
        if raw.shape != (h, w):
            raw = np.array(Image.fromarray(raw).resize((w, h), Image.NEAREST))
        cache[ci] = raw
    raw = cache[ci]
    h, w = raw.shape
    y, x = ds._coords(ci, pi, h, w, None)        # evaluation coordinates ignore the label
    ps = ds.cfg.patch_size
    p = raw[y:y + ps, x:x + ps]
    if p.shape != (ps, ps):
        p = np.pad(p, ((0, ps - p.shape[0]), (0, ps - p.shape[1])))
    return p


def per_grade_counts(model, ds, cfg, device) -> dict:
    """{core_id: {label value: [pixels, pixels predicted tumour]}}."""
    import torch
    from torch.utils.data import DataLoader
    from .engine import _forward

    if ds.train:
        raise ValueError("per-grade counts are for evaluation datasets only")
    loader = DataLoader(ds, batch_size=cfg.train.batch_size, shuffle=False,
                        num_workers=cfg.train.num_workers, pin_memory=True)
    model.eval()
    out: dict = {}
    cache: dict = {}
    i = 0
    with torch.no_grad():
        for batch in loader:
            logits, _ = _forward(model, batch["image"].to(device, non_blocking=True))
            pred = (torch.sigmoid(logits.float()) > cfg.train.threshold).cpu().numpy()
            pred = pred.reshape(pred.shape[0], pred.shape[-2], pred.shape[-1])
            for b in range(pred.shape[0]):
                raw = raw_grade_patch(ds, i, cache)
                core_id = ds.cores[ds.index[i][0]].core_id
                rec = out.setdefault(core_id, {})
                vals, n_pix = np.unique(raw, return_counts=True)
                for v, n in zip(vals.tolist(), n_pix.tolist()):
                    if v == 0:
                        continue
                    pos = int(pred[b][raw == v].sum())
                    cur = rec.setdefault(str(v), [0, 0])
                    cur[0] += int(n)
                    cur[1] += pos
                i += 1
    return out


WEIGHTS_FILE = "model_trainable.pt"


def save_trainable_weights(model, run_dir: str) -> str:
    """Save every trained parameter plus all buffers (fp16), not the frozen encoder.

    Rebuild the model from the same config (which downloads the frozen
    encoder) and call `model.load_state_dict(sd, strict=False)`.
    """
    import torch
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    sd = {}
    for k, v in model.state_dict().items():
        if k in trainable or k not in dict(model.named_parameters()):
            sd[k] = v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu()
    path = os.path.join(run_dir, WEIGHTS_FILE)
    torch.save(sd, path)
    return path


def save_per_grade(run_dir: str, counts: dict) -> str:
    path = os.path.join(run_dir, PER_GRADE_FILE)
    with open(path, "w") as fh:
        json.dump(counts, fh)
    return path
