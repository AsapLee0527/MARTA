# MARTA

**Task-driven Sparse Subnetwork Selection for Interpretable FC--SC Brain Disorder Diagnosis**

This repository contains a reference implementation accompanying the paper.
MARTA learns a *shared subject-specific hard ROI mask* with one-step
group-relative reinforcement learning, encodes the masked FC with a
Transformer and the masked SC with a mask-first DHT-HyperGNN, and fuses
the two streams through SC-anchored directional cross-attention before
classification.

## Repository layout

```
MARTA/
├── config.py        # Dataclass-based configuration (data / model / RL / train)
├── datasets.py      # Paired FC--SC dataset + site-aware K-Fold splitter
├── model.py         # MaskPolicy, FC Transformer, DHT-HyperGNN, fusion, MARTA
├── main.py          # Training / evaluation entry-point
├── requirements.txt # Python dependencies
└── README.md
```

## Installation

```bash
conda create -n marta python=3.10 -y
conda activate marta
pip install -r requirements.txt
```

## Quick start

A two-epoch sanity check on synthetic data (no real cohort required):

```bash
python main.py --dataset ABIDE_II --smoke-test --device cpu
```

A full run on a prepared cohort:

```bash
python main.py --dataset ABIDE_II --data-root ./data --device cuda
```

## Datasets

MARTA is evaluated on three publicly available multi-site cohorts.
Access requires registration with the original data providers; we do
**not** redistribute imaging data here.

| Dataset    | Subjects (NC / patients) | Modalities | Public access link |
|------------|--------------------------|------------|--------------------|
| ABIDE I    | 557 NC / 520 ASD         | rs-fMRI + T1 | <http://fcon_1000.projects.nitrc.org/indi/abide/abide_I.html> |
| ABIDE II   | 421 NC / 335 ASD         | rs-fMRI + T1 | <http://fcon_1000.projects.nitrc.org/indi/abide/abide_II.html> |
| ADHD-200   | 475 NC / 278 ADHD        | rs-fMRI + T1 | <http://fcon_1000.projects.nitrc.org/indi/adhd200/> |

Preprocessing tooling we relied on:

- **fMRIPrep** for rs-fMRI / T1 preprocessing — <https://fmriprep.org>
- **Schaefer-100 atlas** for ABIDE — <https://github.com/ThomasYeoLab/CBIG/tree/master/stable_projects/brain_parcellation/Schaefer2018_LocalGlobal>
- **AAL-116 atlas** for ADHD-200 — <https://www.gin.cnrs.fr/en/tools/aal/>
- **MIND** (cortical morphological similarity SC) — <https://github.com/isebenius/MIND>

### Expected on-disk cache layout

`datasets.py` consumes a tiny ``.npy`` cache. After preprocessing,
arrange the four arrays as follows under ``--data-root``:

```
<data-root>/<DATASET_NAME>/
    fc.npy        (N, R, R)  float32   functional connectivity
    sc.npy        (N, R, R)  float32   MIND structural similarity
    labels.npy    (N,)       int64     0 = NC, 1 = patient
    sites.npy     (N,)       int32     scanner / site identifiers (optional)
```

When the cache is missing, the loader falls back to a small synthetic
generator so the training loop can still be exercised end-to-end.

## Reproducing the protocol

The default ``MARTAConfig`` matches the protocol used in the paper:

- group-stratified site-aware 5-fold cross-validation;
- AdamW with `lr=5e-4`, `weight_decay=1e-4`, gradient clipping `1.0`;
- 200 epochs, batch size 32, warmup 20 epochs, early stopping (patience 20);
- one-step group-relative RL with `G=4`, `λ_cmp=0.02`, `λ_ent=1e-3`.

Per-fold metrics (ACC, AUC, SEN, SPE, balanced accuracy) and the
five-fold mean ± std are printed at the end of training.

## Citation

If you use this code, please cite the accompanying paper.
A BibTeX entry will be added once the paper is published.

## License

Released for academic / research use.
