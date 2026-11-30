"""Utilities for Step-1 Normality Evidence Space.

This module deliberately contains NO counterfactual generator and NO router.
Its only job is to make the three existing anomaly cues explicit, comparable,
and diagnosable:

    A: appearance / embedding-memory evidence
    G: global relational (REFI KNN) evidence
    L: local contextual (REFI affinity) evidence

The calibrated evidence value is the empirical normal CDF percentile

    E_e(s) = F_e^normal(s) in [0, 1],

fitted exclusively on normal training scores.
"""

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class EvidenceBundle:
    """Container for aligned patch-level evidence."""

    app_raw: np.ndarray
    global_raw: np.ndarray
    local_raw: np.ndarray
    app: np.ndarray
    global_: np.ndarray
    local: np.ndarray

    def __len__(self):
        return len(self.app_raw)

    def stack_raw(self) -> np.ndarray:
        return np.stack([self.app_raw, self.global_raw, self.local_raw], axis=1)

    def stack(self) -> np.ndarray:
        return np.stack([self.app, self.global_, self.local], axis=1)


class QuantileEvidenceCalibrator:
    """Robust affine calibration using only normal training scores.

    For an upper-tail anomaly score ``s`` we define

        E(s) = (s - Q50_normal) / (Q95_normal - Q50_normal).

    Hence E=0 corresponds to the normal median and E=1 to the normal 95th
    percentile. Crucially, this mapping is affine and does NOT saturate for
    scores beyond the training maximum. It therefore preserves within-branch
    ranking exactly and keeps extreme test anomalies distinguishable.

    This is intentionally used instead of a finite-sample ECDF. The ECDF is
    attractive as a percentile mapping, but all scores above the largest
    normal training score collapse to one value, creating massive ties on
    strongly anomalous series and corrupting AUROC / strongest-branch analysis.
    """

    def __init__(self, center_q: float = 0.50, reference_q: float = 0.95):
        if not (0.0 <= center_q < reference_q <= 1.0):
            raise ValueError('require 0 <= center_q < reference_q <= 1')
        self.center_q = float(center_q)
        self.reference_q = float(reference_q)
        self.sorted_scores: Optional[np.ndarray] = None
        self.center: Optional[float] = None
        self.scale: Optional[float] = None

    def fit(self, normal_scores):
        x = np.asarray(normal_scores, dtype=np.float64).reshape(-1)
        x = x[np.isfinite(x)]
        if x.size == 0:
            raise ValueError('normal_scores contains no finite values')
        self.sorted_scores = np.sort(x)
        self.center = float(np.quantile(x, self.center_q))
        ref = float(np.quantile(x, self.reference_q))
        scale = ref - self.center

        # Robust fallbacks for nearly-degenerate normal score distributions.
        eps = max(1e-12, abs(self.center) * 1e-8)
        if not np.isfinite(scale) or scale <= eps:
            q25, q75 = np.quantile(x, [0.25, 0.75])
            scale = float(q75 - q25)
        if not np.isfinite(scale) or scale <= eps:
            mad = float(np.median(np.abs(x - np.median(x))))
            scale = 1.4826 * mad
        if not np.isfinite(scale) or scale <= eps:
            scale = float(np.std(x))
        if not np.isfinite(scale) or scale <= eps:
            scale = 1.0
        self.scale = float(scale)
        return self

    @property
    def n(self) -> int:
        if self.sorted_scores is None:
            raise RuntimeError('Calibrator has not been fitted')
        return int(self.sorted_scores.size)

    def transform(self, scores) -> np.ndarray:
        if self.center is None or self.scale is None:
            raise RuntimeError('Call fit() before transform()')
        x = np.asarray(scores, dtype=np.float64).reshape(-1)
        e = (x - self.center) / self.scale
        e = np.nan_to_num(e, nan=0.0, posinf=1e6, neginf=-1e6)
        return e.astype(np.float32)

    def raw_quantile(self, q: float) -> float:
        if self.sorted_scores is None:
            raise RuntimeError('Call fit() before raw_quantile()')
        return float(np.quantile(self.sorted_scores, q))

    @property
    def reference_threshold(self) -> float:
        # By construction Q_reference maps to 1.0.
        return 1.0

    def summary(self) -> Dict[str, float]:
        if self.sorted_scores is None:
            raise RuntimeError('Call fit() before summary()')
        x = self.sorted_scores
        return {
            'n': int(x.size),
            'min': float(np.min(x)),
            'mean': float(np.mean(x)),
            'std': float(np.std(x)),
            'q50': float(np.quantile(x, 0.50)),
            'q90': float(np.quantile(x, 0.90)),
            'q95': float(np.quantile(x, 0.95)),
            'q99': float(np.quantile(x, 0.99)),
            'max': float(np.max(x)),
            'calibration_center': float(self.center),
            'calibration_scale': float(self.scale),
            'reference_threshold': 1.0,
        }


@torch.inference_mode()
def extract_embeddings(model, patches: torch.Tensor, device, batch_size: int = 4096) -> torch.Tensor:
    """Encode an index-ordered patch tensor into CPU embeddings."""
    model.eval()
    chunks = []
    n = int(patches.size(0))
    bs = max(1, int(batch_size))
    for st in range(0, n, bs):
        xb = patches[st:st + bs].to(device, non_blocking=True, dtype=torch.float32)
        h = model.embedding(xb)
        h = torch.nan_to_num(h, nan=0.0, posinf=0.0, neginf=0.0)
        chunks.append(h.detach().cpu().float())
    if not chunks:
        return torch.empty((0, 0), dtype=torch.float32)
    return torch.cat(chunks, dim=0)


@torch.inference_mode()
def cosine_knn_scores_from_embeddings(
    query_embeddings: torch.Tensor,
    memory_bank: torch.Tensor,
    device,
    top_k: int = 3,
    batch_size: int = 8192,
    query_indices: Optional[torch.Tensor] = None,
    memory_indices: Optional[torch.Tensor] = None,
) -> np.ndarray:

    if query_embeddings.ndim != 2 or memory_bank.ndim != 2:
        raise ValueError("query_embeddings and memory_bank must both be 2-D")
    if memory_bank.size(0) < 1:
        raise ValueError("memory_bank is empty")

    bank = memory_bank.to(device, dtype=torch.float32)
    bank = F.normalize(bank, dim=1, eps=1e-12)
    bank = torch.nan_to_num(bank, nan=0.0, posinf=0.0, neginf=0.0)

    use_identity_mask = query_indices is not None and memory_indices is not None
    if use_identity_mask:
        qi_all = torch.as_tensor(query_indices).reshape(-1).long()
        mi = torch.as_tensor(memory_indices).reshape(-1).long().to(device)
        if qi_all.numel() != query_embeddings.size(0):
            raise ValueError("query_indices length does not match query embeddings")
        if mi.numel() != bank.size(0):
            raise ValueError("memory_indices length does not match memory bank")
    else:
        qi_all = None
        mi = None

    # With identity masking, at most one bank vector is removed per query.
    available = bank.size(0) - (1 if use_identity_mask and bank.size(0) > 1 else 0)
    kk = max(1, min(int(top_k), available))

    out = []
    bs = max(1, int(batch_size))
    for st in range(0, query_embeddings.size(0), bs):
        q = query_embeddings[st:st + bs].to(device, dtype=torch.float32)
        q = F.normalize(q, dim=1, eps=1e-12)
        q = torch.nan_to_num(q, nan=0.0, posinf=0.0, neginf=0.0)

        sims = q @ bank.T
        sims = torch.nan_to_num(sims, nan=-1.0, posinf=1.0, neginf=-1.0)

        if use_identity_mask and bank.size(0) > 1:
            qi = qi_all[st:st + q.size(0)].to(device)
            same = qi[:, None].eq(mi[None, :])
            sims = sims.masked_fill(same, -float("inf"))

        top_sim, _ = torch.topk(sims, k=kk, dim=1, largest=True)
        d = 1.0 - top_sim
        s = d.mean(dim=1)
        s = torch.nan_to_num(s, nan=1.0, posinf=2.0, neginf=0.0)
        out.append(s.cpu())

    return torch.cat(out, dim=0).numpy().astype(np.float32)


def patch_labels_from_points(point_labels, patch_size: int) -> np.ndarray:
    """Patch label = 1 iff at least one anomalous point lies inside the patch."""
    y = np.asarray(point_labels).reshape(-1)
    y = (y > 0).astype(np.int64)
    w = int(patch_size)
    if len(y) < w:
        return np.zeros(0, dtype=np.int64)
    cs = np.concatenate([[0], np.cumsum(y, dtype=np.int64)])
    sums = cs[w:] - cs[:-w]
    return (sums > 0).astype(np.int64)


def strongest_evidence_stats(labels, app, global_, local, tie_rtol=1e-6, tie_atol=1e-8) -> Dict[str, float]:
    """Tie-aware strongest-branch analysis on true anomalous locations.

    Unlike ``argmax``, this function does not silently award equal maxima to
    Appearance merely because it is the first column. Unique-winner rates and
    tie rates are reported separately.
    """
    y = np.asarray(labels).reshape(-1) > 0
    E = np.stack([
        np.asarray(app).reshape(-1),
        np.asarray(global_).reshape(-1),
        np.asarray(local).reshape(-1),
    ], axis=1)
    if len(y) != len(E):
        raise ValueError('labels/evidence length mismatch')
    names = ['appearance', 'global', 'local']
    result: Dict[str, float] = {'n_anomaly': int(y.sum())}
    if y.sum() == 0:
        for n in names:
            result[f'strongest_{n}_count'] = 0
            result[f'strongest_{n}_rate'] = 0.0
            result[f'strongest_{n}_any_count'] = 0
            result[f'strongest_{n}_any_rate'] = 0.0
        result['strongest_tie_count'] = 0
        result['strongest_tie_rate'] = 0.0
        return result

    Ea = E[y]
    mx = Ea.max(axis=1, keepdims=True)
    is_max = np.isclose(Ea, mx, rtol=tie_rtol, atol=tie_atol)
    nmax = is_max.sum(axis=1)
    unique = nmax == 1
    denom = float(len(Ea))
    for i, n in enumerate(names):
        any_c = int(is_max[:, i].sum())
        unique_c = int((unique & is_max[:, i]).sum())
        result[f'strongest_{n}_count'] = unique_c
        result[f'strongest_{n}_rate'] = unique_c / denom
        result[f'strongest_{n}_any_count'] = any_c
        result[f'strongest_{n}_any_rate'] = any_c / denom
    tie_c = int((nmax > 1).sum())
    result['strongest_tie_count'] = tie_c
    result['strongest_tie_rate'] = tie_c / denom
    return result


def overlap_stats(labels, app, global_, local, threshold: float = 0.95) -> Dict[str, float]:
    """Thresholded branch overlap and unique true-anomaly discovery statistics.

    The threshold is applied in calibrated evidence space, so 0.95 means the
    branch score exceeds roughly the 95th percentile of normal training scores.
    """
    y = np.asarray(labels).reshape(-1) > 0
    A = np.asarray(app).reshape(-1) >= threshold
    G = np.asarray(global_).reshape(-1) >= threshold
    L = np.asarray(local).reshape(-1) >= threshold
    if not (len(y) == len(A) == len(G) == len(L)):
        raise ValueError("labels/evidence length mismatch")

    code = A.astype(np.int8) + 2 * G.astype(np.int8) + 4 * L.astype(np.int8)
    names = {
        0: "none",
        1: "A_only",
        2: "G_only",
        3: "AG",
        4: "L_only",
        5: "AL",
        6: "GL",
        7: "AGL",
    }
    result: Dict[str, float] = {
        "threshold": float(threshold),
        "n_points": int(len(y)),
        "n_anomaly": int(y.sum()),
    }
    denom_anom = max(1, int(y.sum()))

    for c, name in names.items():
        mask = code == c
        result[f"all_{name}_count"] = int(mask.sum())
        tp = int((mask & y).sum())
        result[f"anom_{name}_count"] = tp
        result[f"anom_{name}_rate"] = tp / float(denom_anom)

    # Per-branch detection and unique-set precision.
    for name, det in [("A", A), ("G", G), ("L", L)]:
        pred = int(det.sum())
        tp = int((det & y).sum())
        result[f"{name}_pred_count"] = pred
        result[f"{name}_tp_count"] = tp
        result[f"{name}_recall_at_evidence_threshold"] = tp / float(denom_anom)
        result[f"{name}_precision_at_evidence_threshold"] = tp / float(max(1, pred))

    return result
