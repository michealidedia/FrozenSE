# FrozenSE

**FrozenSE: A framework for frozen foundation encoders in prostate cancer histopathology segmentation.**

Published in *Array* 33 (2027) 101612 · [doi:10.1016/j.array.2026.101612](https://doi.org/10.1016/j.array.2026.101612) · open access (CC BY 4.0)

FrozenSE turns a pretrained foundation encoder into a prompt-free tumour segmenter while keeping most of it frozen. Only the last encoder blocks are fine-tuned, and a 1.44 M-parameter decoder with squeeze-and-excitation (SE) blocks and two skip connections is trained. The same decoder and training protocol work with three encoders:

| Model | Encoder | Pretraining | Total / trainable parameters |
|---|---|---|---|
| **FrozenSE-SAM** | MobileSAM TinyViT | Distilled from SAM (natural images) | 7.19 M / 4.59 M |
| **FrozenSE-Phikon** | Phikon ViT-B/16 | iBOT on histology tiles | 87.85 M / 16.23 M |
| **FrozenSE-UNI** | UNI ViT-L/16 | DINOv2 on histology tiles | 305.52 M / 27.37 M |

![Main results](docs/main_results.png)

## Results

Leave-one-slide-out cross-validation on the 193 labelled cores of the [Gleason 2019 Challenge](https://gleason2019.grand-challenge.org/) (six slides, one centre). Each fold trains on 35 annotated cores, with 35 patches sampled from each (1,225 training patches). A separate validation slide drives all model selection, and every core is tested exactly once, on a slide the model has never seen. FrozenSE-UNI was trained three times; the ImageNet U-Net and both UNI ablations twice. Values for these models are run means (per-core Dice averaged over runs, then pooled).

| Model | Runs | Dice (%) [95% CI] | Single runs | IoU (%) | HD95 (µm) | Dice SD across slides |
|---|---|---|---|---|---|---|
| **FrozenSE-UNI** | 3 | **69.6** [66.6, 72.3] | 71.4, 66.8, 70.5 | 64.7 | 17.9 | 8.8 |
| FrozenSE-Phikon | 1 | 67.0 [63.5, 70.5] | | 62.3 | 18.4 | 12.7 |
| U-Net, ImageNet ResNet-34 | 2 | 66.5 [62.6, 70.5] | 66.6, 66.5 | 62.7 | 21.2 | 13.4 |
| U-Net, from scratch | 1 | 65.8 [61.8, 69.7] | | 61.9 | 22.2 | 13.1 |
| FrozenSE-SAM | 1 | 65.1 [61.2, 69.0] | | 61.0 | 22.2 | 12.9 |
| nnU-Net v2 (2D) | 1 | 63.0 [59.4, 66.5] | | 58.9 | 21.2 | 13.0 |
| MobileSAM, zero-shot | 1 | 52.6 [49.0, 56.2] | | 48.3 | 42.0 | 12.1 |

- **FrozenSE-UNI** has the highest mean Dice: 3.0 points above the pretrained U-Net (95% CI 1.1 to 4.9) and 6.6 points above nnU-Net, while training 9% of its parameters. The per-core Wilcoxon test against the U-Net is not significant (p = 0.45; median per-core difference −1.0 point): the gain is concentrated on one slide and on tumour-free tissue.
- On the hardest held-out slide (slide 7) it scores 53.3% (runs: 61.5, 45.2, 53.3), against 41.8% for the U-Net; every other model scores 36% to 42% there.
- It leaves 47% of tumour-free patches correctly empty, against 28% for the pretrained U-Net, and labels 19% of benign pixels as tumour against 73%.
- It varies more between runs (SD 2.4 points) than the U-Net (0.1 point).
- **FrozenSE-SAM**, the smallest model, comes within 1.4 points of the pretrained U-Net with 5.3 times fewer trainable parameters. With **5 annotated cores** instead of 35, it keeps 98.7% of its accuracy (three independent draws).

### What FrozenSE adds to the encoder

Removing either component of the framework from FrozenSE-UNI, on all six folds, two runs each:

| UNI configuration | Trainable params | Dice (%) [95% CI] | Slide 7 Dice (%) | Tumour-free patches left empty |
|---|---|---|---|---|
| **FrozenSE-UNI** (SE decoder + last two blocks fine-tuned) | 27.4 M | **69.6** [66.6, 72.3] | **53.3** | **47.4%** |
| Linear head instead of the FrozenSE decoder | 25.2 M | 67.0 [63.5, 70.4] | 42.9 | 32.0% |
| FrozenSE decoder, encoder fully frozen | 2.2 M | 66.7 [63.2, 70.3] | 40.9 | 33.3% |

Each reduced model loses 2.6 to 2.8 Dice points (Holm-adjusted p < 0.001) and falls to the level of the pretrained U-Net, including on the hardest slide. Within runs that share an evaluation-patch draw the direction is the same, but the size depends on the run (1.9 points with seed 42, 3.7 to 4.2 points with seed 1042).

### Sensitivity and per-pattern detection

- **Decoder width** (FrozenSE-SAM, folds 0, 2, 4): halving the decoder (0.48 M parameters) costs 0.99 points and doubling it (4.83 M) costs 0.75 points against the 1.44 M decoder.
- **Tversky weights**: α = β = 0.5, α = 0.6/β = 0.4 and α = 0.3/β = 0.7 cost 0.74, 1.70 and 1.60 points against the chosen α = 0.4, β = 0.6 (all Holm p < 0.001).
- **Gleason patterns**: FrozenSE-UNI detects 84.8%, 85.1% and 78.5% of pattern 3, 4 and 5 pixels, against 96.7%, 96.7% and 90.8% for the U-Net. Its loss of sensitivity is similar across patterns, and it gains a large reduction in false positives on benign tissue.

These results come from one public dataset from a single centre. Patient identifiers are not released, so patient overlap between folds cannot be excluded, and external validation is still needed.

Every number above can be recomputed from the saved per-patch results in this repository (see [Recompute the tables and figures](#1-recompute-the-tables-and-figures)).

## Repository layout

```
frozense/      the Python package: models, data, training, metrics, cross-validation
notebooks/     the two notebooks that ran every experiment (Kaggle or Colab)
analysis/      scripts that rebuild the result tables and figures from saved runs
results/       per-patch results of every fold, result tables, fold manifests
figures/       the paper's figures (vector PDF and 1000 dpi PNG)
tests/         checks of the split, consensus labels, resuming and aggregation
scripts/       helper to package the code for Kaggle
docs/          step-by-step reproduction guide and method notes
```

## Quick start

### 1. Recompute the tables and figures

No GPU and no dataset are needed. This rebuilds every result table and figure from the saved runs.

```bash
git clone https://github.com/michealidedia/FrozenSE.git
cd FrozenSE
pip install numpy scipy matplotlib pillow
unzip -q results/raw_runs.zip -d runs
python analysis/compute_statistics.py runs results/tables        # single-run tables (first runs)
python analysis/replicate_statistics.py runs results/tables      # run means, sensitivity, per-pattern tables
python analysis/make_figures_replicates.py runs results/tables figures   # Figures 1, 3-8 at 1000 dpi
```

Figure 2 needs the H&E source image for its two photograph panels; pass its path as a fourth argument to redraw it.

### 2. Use a model in your own code

```python
import torch
from frozense.config import ModelConfig
from frozense.models import build_model

cfg = ModelConfig(arch="pfm_phikon",            # or "pfm_uni", "frozense_sam"
                  use_skip_connections=True,
                  unfreeze_last_n_blocks=2)     # 1 for "frozense_sam"
model = build_model(cfg, target_size=512)

x = torch.randn(1, 3, 512, 512)                 # ImageNet-normalised H&E patch
logits, _ = model(x)                            # (1, 1, 512, 512)
mask = torch.sigmoid(logits) > 0.5
```

- `pfm_phikon` downloads Phikon from Hugging Face (public).
- `pfm_uni` needs approved access to [MahmoodLab/UNI](https://huggingface.co/MahmoodLab/UNI) and the `HF_TOKEN` environment variable.
- `frozense_sam` needs the official `mobile_sam.pt` weights; set `sam_checkpoint` in `ModelConfig` to their path.

### 3. Retrain everything

The experiments were run on Kaggle with two T4 GPUs. [docs/REPRODUCE.md](docs/REPRODUCE.md) gives the steps, inputs, settings and expected run times.

## Installation

```bash
pip install -r requirements.txt
pip install git+https://github.com/ChaoningZhang/MobileSAM.git   # for FrozenSE-SAM and zero-shot MobileSAM
```

The versions in `requirements.txt` are the ones the reported runs used (Python 3.13, PyTorch 2.11).

## Tests

```bash
for t in tests/test_*.py; do python "$t"; done
```

The tests need no GPU and no dataset. To run the whole pipeline (every architecture, ablation and loss, cross-validation with resume, tables) on a small synthetic dataset on the CPU:

```bash
python tests/e2e_cpu_smoke.py path/to/mobile_sam.pt
```

## Data
The Gleason 2019 images and pathologist annotations are publicly available from the challenge organizers (Nir et al., 2018).
The Gleason 2019 data are distributed by the challenge organisers and are not included here. The study uses the 193 cores that carry consensus labels (folders `imagesTr`, `imagesVal`, `Generated_Labels_Train`, `labelsVal`) and the per-pathologist maps (`annotations/Map1` to `Map6`). `results/fold_manifests/` lists the cores in every partition of every fold.

## Citation

If you use this code or these results, please cite:

Jerry Emmanuel, Micheal Anthony, Jelili Oyelade. FrozenSE: A framework for frozen foundation encoders in prostate cancer histopathology segmentation. *Array*, Volume 33, 2027, 101612. ISSN 2590-0056. https://doi.org/10.1016/j.array.2026.101612

```bibtex
@article{emmanuel2027frozense,
  title   = {FrozenSE: A framework for frozen foundation encoders in prostate cancer histopathology segmentation},
  author  = {Emmanuel, Jerry and Anthony, Micheal and Oyelade, Jelili},
  journal = {Array},
  volume  = {33},
  pages   = {101612},
  year    = {2027},
  issn    = {2590-0056},
  doi     = {10.1016/j.array.2026.101612},
  url     = {https://doi.org/10.1016/j.array.2026.101612}
}
```

## Acknowledgements

This work builds on [MobileSAM](https://github.com/ChaoningZhang/MobileSAM), [Phikon](https://huggingface.co/owkin/phikon), [UNI](https://huggingface.co/MahmoodLab/UNI), [nnU-Net](https://github.com/MIC-DKFZ/nnUNet) and [segmentation_models.pytorch](https://github.com/qubvel-org/segmentation_models.pytorch). Each encoder is subject to its own licence; UNI in particular is released for non-commercial academic research.

The research was funded by the World Bank through the Covenant Applied Informatics and Communication African Centre of Excellence (CApIC-ACE), Covenant University.

## Licence

The code in this repository is released under the [MIT Licence](LICENSE).
