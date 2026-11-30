import warnings

import torch
import torch.nn.functional as F
import numpy as np


@torch.inference_mode()
def calculate_lof_scores(model, data_loader, memory_bank, device, top_k=3, eps=1e-6):
    """
    LOF-style relative-density score.
    """
    model.eval()
    mb = F.normalize(memory_bank.to(device, dtype=torch.float32), dim=1, eps=1e-12)
    M = mb.shape[0]
    k = min(top_k, max(1, M - 1))

    # precompute each core's own local scale = mean dist to its k nearest cores
    core_sims = mb @ mb.T                                  # (M, M)
    core_sims = torch.nan_to_num(core_sims, nan=-1.0, posinf=1.0, neginf=-1.0)
    core_sims.fill_diagonal_(-float('inf'))                # exclude self
    ctop_sim, _ = torch.topk(core_sims, k=k, dim=1, largest=True)
    core_scale = (1.0 - ctop_sim).mean(dim=1)              # (M,) local packing scale
    core_scale = torch.nan_to_num(core_scale, nan=eps, posinf=1.0, neginf=eps)

    all_scores = []
    for data, batch_indices in data_loader:
        data = data.to(device, non_blocking=True, dtype=torch.float32)
        feats = model.embedding(data)
        feats = torch.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)
        feats = F.normalize(feats, dim=1, eps=1e-12)
        feats = torch.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)

        sims = feats @ mb.T                                # (B, M)
        sims = torch.nan_to_num(sims, nan=-1.0, posinf=1.0, neginf=-1.0)
        topk_sim, topk_idx = torch.topk(sims, k=k, dim=1, largest=True)
        d_x = (1.0 - topk_sim).mean(dim=1)                 # (B,) test local distance
        nbr_scale = core_scale[topk_idx].mean(dim=1)       # (B,) neighbours' packing scale
        lof = d_x / (nbr_scale + eps)                      # (B,) relative density ratio

        lof = torch.nan_to_num(lof, nan=1.0, posinf=1.0, neginf=0.0)
        all_scores.extend(lof.cpu().tolist())
    return np.asarray(all_scores, dtype=np.float32)


@torch.inference_mode()
def calculate_mode_entropy_scores(model, data_loader, device, cls_temp=0.1):
    model.eval()
    all_scores = []
    for data, _ in data_loader:
        data = data.to(device, non_blocking=True, dtype=torch.float32)
        h = model.embedding(data)
        h = torch.nan_to_num(h, nan=0.0, posinf=0.0, neginf=0.0)
        e = model.mode_entropy(h, cls_temp=cls_temp)
        e = torch.nan_to_num(e, nan=0.0, posinf=0.0, neginf=0.0)
        all_scores.extend(e.cpu().tolist())
    return np.asarray(all_scores, dtype=np.float32)


# Patch-to-point score distribution
def distribute_patch_scores_to_points(patch_scores, patch_size, num_points):
    patch_scores = np.nan_to_num(np.asarray(patch_scores, dtype=np.float32),
                                 nan=0.0, posinf=0.0, neginf=0.0)

    kernel = np.ones(patch_size, dtype=np.float32)
    sums = np.convolve(patch_scores, kernel, mode='full')[:num_points]
    counts = np.convolve(np.ones_like(patch_scores), kernel, mode='full')[:num_points]

    point_scores = np.divide(
        sums, counts,
        out=np.zeros(num_points, dtype=np.float32),
        where=counts != 0
    )
    return np.nan_to_num(point_scores, nan=0.0, posinf=0.0, neginf=0.0)


def _zscore(a):
    a = np.asarray(a, dtype=np.float32)
    mu = a.mean()
    sd = a.std()
    if sd < 1e-8:
        return np.zeros_like(a)
    return (a - mu) / sd


def fuse_patch_scores(embed_scores, refi_scores, gamma=0.5, name='refi'):
    embed_scores = np.asarray(embed_scores, dtype=np.float32)
    refi_scores = np.asarray(refi_scores, dtype=np.float32)
    if len(embed_scores) != len(refi_scores):
        warnings.warn(
            f"fuse_patch_scores: length mismatch (base={len(embed_scores)}, "
            f"{name}={len(refi_scores)}); truncating to the shorter one. The two "
            f"score vectors are probably not built from the same patch sequence.",
            RuntimeWarning, stacklevel=2)
    n = min(len(embed_scores), len(refi_scores))
    fused = _zscore(embed_scores[:n]) + gamma * _zscore(refi_scores[:n])
    return np.nan_to_num(fused, nan=0.0, posinf=0.0, neginf=0.0)

