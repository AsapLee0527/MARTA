"""
Entry-point for training and evaluating MARTA.

Usage::

    # End-to-end 5-fold CV with the default ABIDE-II preset.
    python main.py --dataset ABIDE_II

    # Quick dry-run on synthetic data (no real cohort needed).
    python main.py --dataset ABIDE_II --smoke-test

The trainer follows the protocol described in the paper: site-aware
group-stratified 5-fold cross-validation, AdamW with warmup and early
stopping, joint optimisation of the diagnosis backbone and the
one-step group-relative RL mask learner.
"""
from __future__ import annotations

import argparse
import os
import time
from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader

from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, roc_auc_score,
    confusion_matrix,
)

from config import get_default_config, MARTAConfig
from datasets import ConnectomeDataset, kfold_splits
from model import MARTA


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="MARTA training entry-point.")
    p.add_argument(
        "--dataset", default="ABIDE_II",
        choices=["ABIDE_I", "ABIDE_II", "ADHD_200"],
    )
    p.add_argument("--data-root", default=None,
                   help="Override cfg.data.root.")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--device", default=None, choices=["cuda", "cpu"])
    p.add_argument("--folds", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--smoke-test", action="store_true",
        help="Run a 2-epoch sanity check on synthetic data.",
    )
    return p.parse_args()


def apply_overrides(cfg: MARTAConfig, args: argparse.Namespace) -> MARTAConfig:
    if args.data_root is not None:
        cfg.data.root = args.data_root
    if args.epochs is not None:
        cfg.train.epochs = args.epochs
    if args.batch_size is not None:
        cfg.train.batch_size = args.batch_size
    if args.lr is not None:
        cfg.train.lr = args.lr
    if args.device is not None:
        cfg.train.device = args.device
    if args.folds is not None:
        cfg.data.cv_folds = args.folds
    cfg.data.seed = args.seed

    if args.smoke_test:
        cfg.train.epochs = 2
        cfg.data.cv_folds = 2
        cfg.train.early_stop_patience = 5
    return cfg


# ---------------------------------------------------------------------------
# Train / eval
# ---------------------------------------------------------------------------

def _device(cfg: MARTAConfig) -> torch.device:
    if cfg.train.device == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(cfg.train.device)


def train_one_fold(
    cfg: MARTAConfig,
    train_set,
    val_set,
    fold_id: int,
) -> Dict[str, float]:
    device = _device(cfg)
    model = MARTA(cfg).to(device)
    optim = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.train.lr,
        weight_decay=cfg.train.weight_decay,
    )
    sched = torch.optim.lr_scheduler.LinearLR(
        optim, start_factor=0.1, end_factor=1.0,
        total_iters=max(1, cfg.train.warmup_epochs),
    )

    train_loader = DataLoader(
        train_set, batch_size=cfg.train.batch_size, shuffle=True, drop_last=False
    )
    val_loader = DataLoader(
        val_set, batch_size=cfg.train.batch_size, shuffle=False
    )

    best_score = -float("inf")
    best_state = None
    bad = 0

    for epoch in range(cfg.train.epochs):
        model.train()
        t0 = time.time()
        running = {"loss": 0.0, "n": 0}
        for fc, sc, y in train_loader:
            fc, sc, y = fc.to(device), sc.to(device), y.to(device)
            optim.zero_grad()
            loss, stats = model.rl_step(fc, sc, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), cfg.train.grad_clip
            )
            optim.step()
            running["loss"] += float(stats["loss"]) * y.size(0)
            running["n"] += y.size(0)
        sched.step()

        # Validation
        metrics = evaluate(model, val_loader, device)
        score = metrics[cfg.train.eval_metric]
        if score > best_score + 1e-6:
            best_score = score
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1

        if epoch % cfg.train.log_every == 0 or epoch == cfg.train.epochs - 1:
            print(
                f"[fold {fold_id}] epoch {epoch:03d} "
                f"loss={running['loss'] / max(1, running['n']):.4f} "
                f"val_acc={metrics['acc']:.4f} val_auc={metrics['auc']:.4f} "
                f"val_balacc={metrics['balanced_acc']:.4f} "
                f"({time.time() - t0:.1f}s)"
            )

        if bad >= cfg.train.early_stop_patience:
            print(f"[fold {fold_id}] early stop at epoch {epoch}.")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    return evaluate(model, val_loader, device)


def evaluate(model, loader, device) -> Dict[str, float]:
    model.eval()
    ys, ps, scores = [], [], []
    with torch.no_grad():
        for fc, sc, y in loader:
            fc, sc = fc.to(device), sc.to(device)
            logits = model(fc, sc)
            prob = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
            pred = logits.argmax(dim=-1).cpu().numpy()
            ys.append(y.numpy())
            ps.append(pred)
            scores.append(prob)
    y_true = np.concatenate(ys)
    y_pred = np.concatenate(ps)
    y_score = np.concatenate(scores)

    acc = accuracy_score(y_true, y_pred)
    bal = balanced_accuracy_score(y_true, y_pred)
    try:
        auc = roc_auc_score(y_true, y_score)
    except ValueError:
        auc = float("nan")
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sen = tp / max(1, tp + fn)
    spe = tn / max(1, tn + fp)
    return {
        "acc": acc, "balanced_acc": bal, "auc": auc, "sen": sen, "spe": spe,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    cfg = apply_overrides(get_default_config(args.dataset), args)

    torch.manual_seed(cfg.data.seed)
    np.random.seed(cfg.data.seed)

    full = ConnectomeDataset(cfg, split="all")
    print(f"[data] dataset={cfg.data.name} N={len(full)} R={cfg.data.n_rois}")

    fold_metrics: List[Dict[str, float]] = []
    for fid, (tr, va) in enumerate(kfold_splits(
        full,
        n_splits=cfg.data.cv_folds,
        site_aware=cfg.data.site_aware,
        seed=cfg.data.seed,
    )):
        print(f"\n[fold {fid}] train={len(tr)} val={len(va)}")
        m = train_one_fold(cfg, tr, va, fid)
        print(f"[fold {fid}] result: {m}")
        fold_metrics.append(m)

    # Aggregate.
    print("\n========== Cross-validated summary ==========")
    keys = ["acc", "balanced_acc", "auc", "sen", "spe"]
    for k in keys:
        vals = np.array([m[k] for m in fold_metrics], dtype=np.float64)
        print(f"  {k:>14s}: {vals.mean() * 100:.2f} ± {vals.std() * 100:.2f}")


if __name__ == "__main__":
    main()
