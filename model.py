"""
MARTA model components.

This file follows the architecture introduced in the paper:

    1. ``MaskPolicy``  -- a per-subject Bernoulli policy over ROI
       retention probabilities, conditioned on the concatenated
       FC and SC node profiles.

    2. ``FCTransformer``  -- a standard Transformer encoder that
       treats masked FC rows as ROI tokens.

    3. ``DHTHyperGNN``  -- a mask-first dual-hypergraph encoder for
       SC. Edges of the masked SC subgraph are lifted into the
       node space of the dual hypergraph; HyperGNN propagation is
       performed there; the result is folded back into the ROI
       space.

    4. ``StructureGuidedFusion``  -- a directional cross-attention
       block where FC is the query and SC is the key/value.

    5. ``MARTA``  -- the full classifier wrapper. ``forward`` performs
       a single deterministic pass; ``rl_step`` performs the
       grouped-RL training step that drives the mask policy.

The implementation follows the equations in the paper but is
simplified for clarity; it is intended as a faithful reference
rather than a fully-tuned production codebase.
"""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 1. Mask policy (one-step group RL)
# ---------------------------------------------------------------------------

class MaskPolicy(nn.Module):
    """Predict per-ROI Bernoulli retention probabilities.

    Inputs are the concatenated rows of the (subject-normalised) FC
    and SC matrices. A lightweight 2-layer MLP produces the logits.
    """

    def __init__(self, n_rois: int, hidden: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.in_dim = 2 * n_rois
        self.net = nn.Sequential(
            nn.Linear(self.in_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, fc: torch.Tensor, sc: torch.Tensor) -> torch.Tensor:
        """Return retention logits of shape ``(B, R)``."""
        feats = torch.cat([fc, sc], dim=-1)            # (B, R, 2R)
        logits = self.net(feats).squeeze(-1)           # (B, R)
        return logits

    def sample(
        self,
        fc: torch.Tensor,
        sc: torch.Tensor,
        n_groups: int = 1,
        deterministic: bool = False,
        threshold: float = 0.5,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Draw ``n_groups`` candidate hard masks per subject.

        Returns a tuple ``(masks, log_probs, probs)`` with shapes
        ``(B, G, R)``, ``(B, G)`` and ``(B, R)`` respectively.
        ``log_probs`` is the joint log-likelihood of each sampled
        mask under the Bernoulli policy.
        """
        logits = self.forward(fc, sc)                  # (B, R)
        probs = torch.sigmoid(logits)
        b, r = probs.shape

        if deterministic:
            masks = (probs >= threshold).float().unsqueeze(1)   # (B, 1, R)
            log_probs = torch.zeros(b, 1, device=probs.device)
            return masks, log_probs, probs

        p_exp = probs.unsqueeze(1).expand(b, n_groups, r)       # (B, G, R)
        masks = torch.bernoulli(p_exp)
        # Joint log-prob of independent Bernoulli decisions.
        eps = 1e-8
        lp = masks * torch.log(p_exp + eps) + (1 - masks) * torch.log(1 - p_exp + eps)
        log_probs = lp.sum(dim=-1)                              # (B, G)
        return masks, log_probs, probs


def apply_mask(adj: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Return :math:`M A M` for the given binary mask."""
    m = mask.unsqueeze(-1)                  # (B, R, 1)
    return adj * m * m.transpose(-1, -2)


# ---------------------------------------------------------------------------
# 2. FC Transformer encoder
# ---------------------------------------------------------------------------

class FCTransformer(nn.Module):
    """Transformer encoder operating on masked FC rows as ROI tokens."""

    def __init__(
        self,
        n_rois: int,
        hidden: int,
        n_layers: int = 2,
        n_heads: int = 4,
        ffn: int = 256,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Linear(n_rois, hidden)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=n_heads,
            dim_feedforward=ffn,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)

    def forward(
        self, masked_fc: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        """Return ROI-level embeddings of shape ``(B, R, H)``."""
        x = self.input_proj(masked_fc)
        # Tokens whose ROI was masked out are forced to zero attention
        # by feeding a key_padding_mask. PyTorch expects True = ignored.
        key_padding = mask < 0.5
        h = self.encoder(x, src_key_padding_mask=key_padding)
        return h * mask.unsqueeze(-1)


# ---------------------------------------------------------------------------
# 3. Mask-first DHT-HyperGNN SC encoder
# ---------------------------------------------------------------------------

class DHTHyperGNN(nn.Module):
    """Mask-first dual-hypergraph SC encoder.

    The SC adjacency is first restricted to retained ROIs. Edges of
    the resulting subgraph become hypernodes; ROIs become hyperedges
    that group all incident edges. A standard HyperGNN propagation
    (Feng et al. 2019) is applied in this dual space, after which an
    edge-to-node aggregation maps the embeddings back to ROI space.
    """

    def __init__(
        self,
        n_rois: int,
        hidden: int,
        n_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.n_rois = n_rois
        self.in_proj = nn.Linear(1, hidden)
        self.layers = nn.ModuleList(
            [nn.Linear(hidden, hidden) for _ in range(n_layers)]
        )
        self.dropout = nn.Dropout(dropout)
        self.act = nn.GELU()

    def forward(
        self, masked_sc: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        """Return ROI-level SC embeddings of shape ``(B, R, H)``."""
        b, r, _ = masked_sc.shape
        # Edge-feature tensor: keep weights on the upper triangle so each
        # undirected edge appears once. (B, M, 1) where M = R*(R-1)/2.
        idx_i, idx_j = torch.triu_indices(r, r, offset=1, device=masked_sc.device)
        edge_w = masked_sc[:, idx_i, idx_j].unsqueeze(-1)        # (B, M, 1)
        z = self.in_proj(edge_w)                                  # (B, M, H)

        # Construct the dual incidence H_dual (R, M): one row per ROI,
        # ones at positions of edges incident to that ROI.
        m_size = idx_i.numel()
        rows = torch.cat([idx_i, idx_j], dim=0)
        cols = torch.cat(
            [torch.arange(m_size, device=masked_sc.device)] * 2, dim=0
        )
        H = torch.zeros(r, m_size, device=masked_sc.device)
        H[rows, cols] = 1.0                                       # (R, M)

        # ROI mask propagated to edges: an edge is alive iff both
        # endpoints survive the shared mask.
        edge_alive = mask[:, idx_i] * mask[:, idx_j]              # (B, M)
        z = z * edge_alive.unsqueeze(-1)

        # Degree normalisation.
        d_v = H.sum(dim=1, keepdim=True).clamp(min=1.0)           # (R, 1)
        d_e = H.sum(dim=0, keepdim=True).clamp(min=1.0)           # (1, M)
        H_norm = H / (d_v.sqrt() * d_e.sqrt())                    # (R, M)

        # Hypergraph propagation in the dual (edge) space.
        # P = H_norm^T H_norm  has shape (M, M); we apply it via H_norm.
        for lin in self.layers:
            agg = torch.einsum("rm,bmh->brh", H_norm, z)          # (B, R, H)
            edge_msg = torch.einsum("rm,brh->bmh", H_norm, agg)   # (B, M, H)
            z = self.dropout(self.act(lin(edge_msg + z)))
            z = z * edge_alive.unsqueeze(-1)

        # Edge-to-node aggregation: embed back to ROI space.
        node = torch.einsum("rm,bmh->brh", H_norm, z)             # (B, R, H)
        node = node * mask.unsqueeze(-1)
        return node


# ---------------------------------------------------------------------------
# 4. Structure-guided directional cross-attention fusion
# ---------------------------------------------------------------------------

class StructureGuidedFusion(nn.Module):
    """Refine FC tokens using SC tokens via directional cross-attention."""

    def __init__(
        self, hidden: int, n_heads: int = 4, dropout: float = 0.1
    ) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(
            hidden, n_heads, dropout=dropout, batch_first=True
        )
        self.norm = nn.LayerNorm(hidden)

    def forward(
        self,
        h_fc: torch.Tensor,
        h_sc: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        key_padding = mask < 0.5
        out, _ = self.attn(
            query=h_fc,
            key=h_sc,
            value=h_sc,
            key_padding_mask=key_padding,
        )
        fused = self.norm(h_fc + out)
        return fused * mask.unsqueeze(-1)


# ---------------------------------------------------------------------------
# 5. Full model
# ---------------------------------------------------------------------------

class MARTA(nn.Module):
    """End-to-end FC--SC diagnosis model with a shared RL mask."""

    def __init__(self, cfg) -> None:
        super().__init__()
        self.cfg = cfg
        n_rois = cfg.data.n_rois
        h = cfg.model.hidden_dim

        self.policy = MaskPolicy(
            n_rois, cfg.model.policy_hidden, cfg.model.policy_dropout
        )
        self.fc_encoder = FCTransformer(
            n_rois, h,
            n_layers=cfg.model.fc_n_layers,
            n_heads=cfg.model.fc_n_heads,
            ffn=cfg.model.fc_ffn_dim,
            dropout=cfg.model.fc_dropout,
        )
        self.sc_encoder = DHTHyperGNN(
            n_rois, h,
            n_layers=cfg.model.sc_hyper_layers,
            dropout=cfg.model.sc_dropout,
        )
        self.fusion = StructureGuidedFusion(
            h,
            n_heads=cfg.model.fusion_n_heads,
            dropout=cfg.model.fusion_dropout,
        )
        self.classifier = nn.Sequential(
            nn.Dropout(cfg.model.cls_dropout),
            nn.Linear(h, h),
            nn.GELU(),
            nn.Dropout(cfg.model.cls_dropout),
            nn.Linear(h, cfg.model.n_classes),
        )

    # ------------------------------------------------------------------
    # Diagnosis branch (mask supplied externally)
    # ------------------------------------------------------------------
    def classify(
        self,
        fc: torch.Tensor,
        sc: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        masked_fc = apply_mask(fc, mask)
        masked_sc = apply_mask(sc, mask)
        h_fc = self.fc_encoder(masked_fc, mask)
        h_sc = self.sc_encoder(masked_sc, mask)
        h = self.fusion(h_fc, h_sc, mask)
        # Mean pool over retained ROIs only.
        denom = mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        g = h.sum(dim=1) / denom
        return self.classifier(g)

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------
    @torch.no_grad()
    def forward(self, fc: torch.Tensor, sc: torch.Tensor) -> torch.Tensor:
        masks, _, _ = self.policy.sample(
            fc, sc, n_groups=1, deterministic=True,
            threshold=self.cfg.rl.eval_threshold,
        )
        return self.classify(fc, sc, masks.squeeze(1))

    # ------------------------------------------------------------------
    # Training step: one-step group-relative RL plus supervised loss
    # ------------------------------------------------------------------
    def rl_step(
        self,
        fc: torch.Tensor,
        sc: torch.Tensor,
        y: torch.Tensor,
    ) -> Tuple[torch.Tensor, dict]:
        cfg = self.cfg
        g = cfg.rl.n_groups
        b, r = fc.shape[0], fc.shape[1]

        masks, log_probs, probs = self.policy.sample(
            fc, sc, n_groups=g, deterministic=False,
        )                                       # masks: (B, G, R)

        # Evaluate every sampled mask through the diagnosis branch.
        fc_rep = fc.unsqueeze(1).expand(b, g, r, r).reshape(b * g, r, r)
        sc_rep = sc.unsqueeze(1).expand(b, g, r, r).reshape(b * g, r, r)
        m_rep = masks.reshape(b * g, r)
        y_rep = y.unsqueeze(1).expand(b, g).reshape(b * g)

        logits = self.classify(fc_rep, sc_rep, m_rep)
        per_sample_ce = F.cross_entropy(logits, y_rep, reduction="none")
        rewards = -per_sample_ce.detach().reshape(b, g)             # (B, G)

        # Group-relative advantage.
        baseline = rewards.mean(dim=1, keepdim=True)
        std = rewards.std(dim=1, keepdim=True).clamp(min=cfg.rl.advantage_eps)
        advantage = (rewards - baseline) / std                       # (B, G)

        # Policy-gradient (REINFORCE-style) loss.
        loss_rl = -(advantage * log_probs).mean()

        # Supervised classification loss (averaged over the group).
        loss_cls = per_sample_ce.mean()

        # Compactness regulariser (averaged over batch and ROIs).
        loss_cmp = masks.mean()

        # Entropy bonus to keep exploration alive.
        eps = 1e-8
        entropy = -(
            probs * torch.log(probs + eps)
            + (1 - probs) * torch.log(1 - probs + eps)
        ).mean()

        loss = (
            loss_cls
            + cfg.rl.lambda_rl * loss_rl
            + cfg.rl.lambda_compactness * loss_cmp
            - cfg.rl.lambda_entropy * entropy
        )
        stats = {
            "loss": loss.detach(),
            "loss_cls": loss_cls.detach(),
            "loss_rl": loss_rl.detach(),
            "loss_cmp": loss_cmp.detach(),
            "entropy": entropy.detach(),
            "mask_density": masks.mean().detach(),
        }
        return loss, stats


__all__ = [
    "MaskPolicy", "FCTransformer", "DHTHyperGNN",
    "StructureGuidedFusion", "MARTA", "apply_mask",
]
