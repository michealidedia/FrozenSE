"""per_grade_counts: counts match the raw label patches the model is scored on."""
import os, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
from PIL import Image
from frozense.config import ExperimentConfig, DataConfig, replace_nested
from frozense.data import Core, PatchDataset
from frozense.pergrade import per_grade_counts, raw_grade_patch


class Half(torch.nn.Module):
    """Calls the left half of every patch tumour."""
    def forward(self, x):
        out = torch.full((x.shape[0], 1, x.shape[2], x.shape[3]), -5.0)
        out[..., : x.shape[3] // 2] = 5.0
        return out


def main():
    d = tempfile.mkdtemp()
    rng = np.random.default_rng(0)
    cores = []
    for k in range(2):
        img = (rng.random((300, 300, 3)) * 255).astype(np.uint8)
        lbl = np.zeros((300, 300), np.uint8)
        lbl[:, :100] = 1; lbl[:, 100:200] = 3; lbl[:, 200:] = 4
        ip, lp = f"{d}/slide00{k}_core{k}.jpg", f"{d}/slide00{k}_core{k}_l.png"
        Image.fromarray(img).save(ip); Image.fromarray(lbl).save(lp)
        cores.append(Core(f"slide00{k}_core{k}", ip, lp, f"slide00{k}"))
    cfg = ExperimentConfig()
    cfg = replace_nested(cfg, **{"data.patch_size": 128, "data.patches_per_core_eval": 3,
                                 "data.tumour_grades": (3, 4, 5), "train.num_workers": 0,
                                 "train.batch_size": 2})
    ds = PatchDataset(cores, cfg.data, cfg.aug, train=False, seed=1)
    counts = per_grade_counts(Half(), ds, cfg, torch.device("cpu"))
    cache = {}
    for core in cores:
        exp = {}
        for i, (ci, _) in enumerate(ds.index):
            if ds.cores[ci].core_id != core.core_id:
                continue
            raw = raw_grade_patch(ds, i, cache)
            # binarised patch used for scoring must agree with the raw patch
            _, binm = ds.raw_patch(i)
            assert np.array_equal(binm.astype(bool), np.isin(raw, (3, 4, 5)))
            for v in (1, 3, 4):
                e = exp.setdefault(str(v), [0, 0])
                e[0] += int((raw == v).sum()); e[1] += int((raw[:, :64] == v).sum())
        got = {k: v for k, v in counts[core.core_id].items()}
        assert got == {k: v for k, v in exp.items() if v[0] > 0}, (got, exp)
    print("per-grade counts: ok")


if __name__ == "__main__":
    main()
