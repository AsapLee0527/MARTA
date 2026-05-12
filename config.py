"""
MARTA: Task-driven Sparse Subnetwork Selection for Interpretable
FC--SC Brain Disorder Diagnosis.

Configuration module. Hyperparameters are grouped by concern
(data / model / RL / training) so that callers can override the
fields they care about without touching unrelated defaults.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Tuple


@dataclass
class DataConfig:
    """Dataset-level configuration."""
    name: str = "ABIDE_II"            # one of: ABIDE_I, ABIDE_II, ADHD_200
    root: str = "./data"              # local cache root, see datasets.py
    n_rois: int = 100                 # 100 for Schaefer-100, 116 for AAL-116
    atlas: str = "Schaefer100"        # parcellation tag
    fc_metric: str = "pearson"
    sc_metric: str = "MIND"           # cortical morphological similarity
    standardize: bool = True
    cv_folds: int = 5
    site_aware: bool = True           # group-stratified site-aware splitting
    seed: int = 42


@dataclass
class ModelConfig:
    """Backbone-architecture configuration."""
    hidden_dim: int = 128
    # Mask policy network (MLP over per-ROI [FC_row || SC_row]).
    policy_hidden: int = 128
    policy_dropout: float = 0.1
    # FC Transformer encoder.
    fc_n_layers: int = 2
    fc_n_heads: int = 4
    fc_ffn_dim: int = 256
    fc_dropout: float = 0.1
    # SC mask-first DHT-HyperGNN encoder.
    sc_hyper_layers: int = 2
    sc_dropout: float = 0.1
    # Structure-guided cross-attention fusion (FC as query, SC as key/value).
    fusion_n_heads: int = 4
    fusion_dropout: float = 0.1
    # Classification head.
    n_classes: int = 2
    cls_dropout: float = 0.2


@dataclass
class RLConfig:
    """One-step group-relative reinforcement learning configuration."""
    n_groups: int = 4                   # G grouped Bernoulli mask samples
    lambda_rl: float = 1.0              # weight of the policy-gradient loss
    lambda_compactness: float = 0.02    # bottleneck regularizer on |mask|
    lambda_entropy: float = 1e-3        # entropy bonus on Bernoulli policy
    advantage_eps: float = 1e-6         # numerical floor on group-std
    eval_threshold: float = 0.5         # deterministic mask threshold at test


@dataclass
class TrainConfig:
    """Optimisation and bookkeeping configuration."""
    epochs: int = 200
    batch_size: int = 32
    lr: float = 5e-4
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    warmup_epochs: int = 20
    early_stop_patience: int = 20
    eval_metric: str = "balanced_acc"   # used for model selection
    device: str = "cuda"                # "cuda" or "cpu"
    log_every: int = 20
    ckpt_dir: str = "./checkpoints"


@dataclass
class MARTAConfig:
    """Top-level configuration aggregating the four sub-configs."""
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    rl: RLConfig = field(default_factory=RLConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------------------
# Convenience presets used by main.py / datasets.py.
# ---------------------------------------------------------------------------

def _preset(name: str, n_rois: int, atlas: str) -> MARTAConfig:
    cfg = MARTAConfig()
    cfg.data.name = name
    cfg.data.n_rois = n_rois
    cfg.data.atlas = atlas
    return cfg


def get_default_config(dataset: str = "ABIDE_II") -> MARTAConfig:
    """Return a sensible default config for the requested cohort."""
    presets = {
        "ABIDE_I":  ("ABIDE_I",  100, "Schaefer100"),
        "ABIDE_II": ("ABIDE_II", 100, "Schaefer100"),
        "ADHD_200": ("ADHD_200", 116, "AAL116"),
    }
    if dataset not in presets:
        raise ValueError(
            f"Unknown dataset '{dataset}'. Expected one of {list(presets)}."
        )
    return _preset(*presets[dataset])


__all__ = [
    "DataConfig", "ModelConfig", "RLConfig", "TrainConfig", "MARTAConfig",
    "get_default_config",
]
