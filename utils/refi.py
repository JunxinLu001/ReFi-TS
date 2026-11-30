import torch
import torch.nn.functional as F
import numpy as np
from sklearn.cluster import MiniBatchKMeans

REFI_DIM = 5  # d1 level-dev, d2 var-ratio (contextual); d3 trend, d4 kurtosis, d5 autocorr (structural)


@torch.no_grad()
def compute_refi_batch(patches: torch.Tensor, k_neighbors: int = 2,
                       eps: float = 1e-8, channel_agg: str = 'mean') -> torch.Tensor:
    """
    Compute a 5-dim REFI vector for every patch.

    Args
    ----
    patches     : (N, C, W) float tensor.
    k_neighbors : number of temporal neighbours on EACH side. Neighbours are
                  taken at non-overlapping offsets (multiples of W) so their
                  statistics are not degenerate under stride-1 patching.
    channel_agg : how to collapse C channels into one representative signal.
                  'mean'   — average all channels (default).
                  'max'    — per-timestep max across channels; preserves the most
                             extreme channel, reduces dilution in multivariate data.
                  'absmax' — per-timestep max of |value|; direction-agnostic extreme.

    Returns
    -------
    refi : (N, 5) float tensor:
        d1  level deviation from neighbours   (contextual)  -> level shift
        d2  log dispersion ratio vs neighbours (contextual) -> variance change
        d3  normalized within-patch trend      (structural) -> trend anomaly
        d4  excess kurtosis                     (structural) -> spike / impulse
        d5  lag-1 autocorrelation               (structural) -> pattern break
    """
    if patches.ndim != 3:
        raise ValueError(f"expected (N, C, W), got shape {tuple(patches.shape)}")

    # Channel aggregation: collapse (N, C, W) -> (N, W)
    if channel_agg == 'max':
        x = patches.max(dim=1).values             # per-timestep channel maximum
    elif channel_agg == 'absmax':
        x = patches.abs().max(dim=1).values       # per-timestep max |value|
    else:
        x = patches.mean(dim=1)                   # channel mean (default)
    N, W = x.shape
    device = x.device

    mu = x.mean(dim=1)                             # (N,)
    var = x.var(dim=1, unbiased=False)             # (N,)

    # --- neighbour statistics (non-overlapping offsets: +-W, +-2W, ...) -------
    offsets = [j * W for j in range(-k_neighbors, k_neighbors + 1) if j != 0]
    idx = torch.arange(N, device=device)
    nbr_mu_sum = torch.zeros(N, device=device)
    nbr_var_sum = torch.zeros(N, device=device)
    nbr_cnt = torch.zeros(N, device=device)
    for off in offsets:
        j = idx + off
        valid = (j >= 0) & (j < N)
        jc = j.clamp(0, N - 1)
        nbr_mu_sum += torch.where(valid, mu[jc], torch.zeros_like(mu))
        nbr_var_sum += torch.where(valid, var[jc], torch.zeros_like(var))
        nbr_cnt += valid.float()
    nbr_cnt = nbr_cnt.clamp_min(1.0)
    mu_nbr = nbr_mu_sum / nbr_cnt                  # (N,)
    var_nbr = nbr_var_sum / nbr_cnt                # (N,)
    sigma_nbr = (var_nbr + eps).sqrt()

    # --- Contextual d1: level deviation (z-score vs neighbourhood) ------------
    d1 = (mu - mu_nbr) / sigma_nbr

    # --- Contextual d2: log dispersion ratio ----------------------------------
    d2 = torch.log((var + eps) / (var_nbr + eps))

    # --- Structural d3: normalized within-patch trend (OLS slope) -------------
    t = torch.arange(W, device=device, dtype=x.dtype)
    t = t - t.mean()
    denom_t = (t * t).sum() + eps
    slope = (x * t).sum(dim=1) / denom_t           # (N,)
    d3 = slope * W / (var + eps).sqrt()            # scale-invariant rise over patch

    # --- Structural d4: excess kurtosis (spike detector) ----------------------
    centered = x - mu.unsqueeze(1)
    m4 = (centered ** 4).mean(dim=1)
    d4 = m4 / (var ** 2 + eps) - 3.0

    # --- Structural d5: lag-1 autocorrelation (smoothness / pattern break) ----
    a = centered[:, :-1]
    b = centered[:, 1:]
    d5 = (a * b).sum(dim=1) / ((centered ** 2).sum(dim=1) + eps)

    refi = torch.stack([d1, d2, d3, d4, d5], dim=1)     # (N, 5)
    refi = torch.nan_to_num(refi, nan=0.0, posinf=0.0, neginf=0.0)
    return refi


class RefiScaler:
    """Z-score standardizer for REFI vectors (the 5 dims live on very
    different scales). Fit on the training patches, reused at inference."""
    def __init__(self, mean: torch.Tensor, std: torch.Tensor):
        self.mean = mean
        self.std = std

    @classmethod
    def fit(cls, refi: torch.Tensor, eps: float = 1e-6):
        mean = refi.mean(dim=0, keepdim=True)
        std = refi.std(dim=0, keepdim=True).clamp_min(eps)
        return cls(mean, std)

    def transform(self, refi: torch.Tensor) -> torch.Tensor:
        return (refi - self.mean.to(refi.device)) / self.std.to(refi.device)


@torch.no_grad()
def build_refi_bank(train_patches: torch.Tensor, k_neighbors: int = 2,
                    num_cores=0.1, channel_agg: str = 'mean'):
    """
    Build the normal-REFI memory bank from training patches.

    channel_agg must be the SAME value used everywhere else in the run
    ('mean'|'max'|'absmax'). It used to be hard-wired to the default here while
    train_model honoured the caller's choice, so with --refi_channel_agg max the
    bank and the test fingerprints were built in two different spaces.

    Returns
    -------
    bank   : (M, 5) standardized REFI prototypes of NORMAL patches
    scaler : RefiScaler (reused to standardize test-time REFI)
    """
    refi = compute_refi_batch(train_patches, k_neighbors=k_neighbors,
                              channel_agg=channel_agg)                  # (N, 5)
    scaler = RefiScaler.fit(refi)
    refi_std = scaler.transform(refi)                                   # (N, 5)

    n = refi_std.size(0)
    if isinstance(num_cores, float):
        k = int(round(num_cores * n))
    else:
        k = int(num_cores)

    k = max(1, min(k, n))
    k = min(k, 2000)                       # cap for speed; REFI space is tiny

    if k >= n:
        return refi_std, scaler

    mbk = MiniBatchKMeans(n_clusters=k, init='k-means++', random_state=42,
                          batch_size=max(8192, k), max_iter=50, n_init=1,
                          reassignment_ratio=0.01)
    mbk.fit(refi_std.cpu().numpy())
    centers = torch.tensor(mbk.cluster_centers_, dtype=refi_std.dtype)

    return centers, scaler


@torch.no_grad()
def compute_refi_std(test_patches: torch.Tensor, scaler: 'RefiScaler',
                     k_neighbors: int = 2, channel_agg: str = 'mean') -> torch.Tensor:
    """
    Compute standardized REFI for test patches ONCE, so the global-KNN and
    affinity scores can share it instead of each recomputing compute_refi_batch
    on the same patches. Returns (Nt, 5) standardized REFI.

    channel_agg must match the value used when the scaler was fit at train time
    ('mean'|'max'|'absmax'), so train/test REFI live in the same space.
    """
    refi = compute_refi_batch(test_patches, k_neighbors=k_neighbors, channel_agg=channel_agg)
    return scaler.transform(refi)



@torch.no_grad()
def refi_affinity_scores(test_patches: torch.Tensor, scaler: 'RefiScaler',
                         k_neighbors: int = 2, refi_std: torch.Tensor = None,
                         channel_agg: str = 'mean') -> np.ndarray:
    """
    REFI-AFFINITY anomaly score (Liu et al. 2026, relational-consistency view).

    Instead of asking "is this fingerprint globally rare?" (refi_anomaly_scores,
    a GLOBAL KNN query), this asks "is this fingerprint LOCALLY consistent with
    its temporal context?". In a graph, a normal node's relational fingerprint
    matches its neighbours'; an anomaly breaks that homogeneity. The time-series
    analogue: within a normal regime, adjacent patches share the same relational
    pattern, so REFI evolves smoothly. A contextual anomaly / regime boundary
    makes REFI jump relative to its neighbours even when the fingerprint itself
    is globally common.

    This is a SECOND-ORDER signal: d1/d2 already measure "value relative to
    neighbours"; affinity measures "the whole relational pattern relative to
    neighbours". It is complementary to the global REFI-KNN score.

        affinity(t) = || REFI_std[t] - mean_{j in N(t)} REFI_std[j] ||_2

    Neighbours N(t) are the non-overlapping temporal windows at offsets
    +-W, +-2W, ... (stride=1), matching compute_refi_batch.

    Parameters
    ----------
    test_patches : (Nt, C, W) test patches (stride-1, index-ordered).
    scaler       : RefiScaler fit on the TRAIN REFI (keeps dims comparable).
    Returns
    -------
    (Nt,) per-patch affinity anomaly score (higher = more locally inconsistent).

    refi_std : optional precomputed (Nt, 5) standardized REFI (see compute_refi_std)
               to avoid recomputing compute_refi_batch on the same patches.
    """
    if refi_std is None:
        refi = compute_refi_batch(test_patches, k_neighbors=k_neighbors,
                                  channel_agg=channel_agg)            # (Nt, 5)
        refi_std = scaler.transform(refi)                             # (Nt, 5)

    Nt = refi_std.size(0)
    W = test_patches.shape[-1]
    device = refi_std.device

    offsets = [j * W for j in range(-k_neighbors, k_neighbors + 1) if j != 0]
    idx = torch.arange(Nt, device=device)
    nbr_sum = torch.zeros_like(refi_std)          # (Nt, 5)
    nbr_cnt = torch.zeros(Nt, 1, device=device)   # (Nt, 1)
    for off in offsets:
        j = idx + off
        valid = (j >= 0) & (j < Nt)
        jc = j.clamp(0, Nt - 1)
        v = valid.unsqueeze(1).float()
        nbr_sum += refi_std[jc] * v
        nbr_cnt += v
    nbr_cnt = nbr_cnt.clamp_min(1.0)
    nbr_mean = nbr_sum / nbr_cnt                   # (Nt, 5) local context fingerprint

    affinity = torch.linalg.norm(refi_std - nbr_mean, dim=1)   # (Nt,)
    affinity = torch.nan_to_num(affinity, nan=0.0, posinf=0.0, neginf=0.0)
    return affinity.cpu().numpy()


def _local_neighbor_mean(x: torch.Tensor, W: int, k_neighbors: int) -> torch.Tensor:
    """Mean of each row's temporal neighbours at non-overlapping offsets
    +-W, +-2W, ... (stride=1). x: (Nt, D) -> (Nt, D)."""
    Nt = x.size(0)
    device = x.device
    offsets = [j * W for j in range(-k_neighbors, k_neighbors + 1) if j != 0]
    idx = torch.arange(Nt, device=device)
    s = torch.zeros_like(x)
    c = torch.zeros(Nt, 1, device=device)
    for off in offsets:
        j = idx + off
        valid = (j >= 0) & (j < Nt)
        jc = j.clamp(0, Nt - 1)
        v = valid.unsqueeze(1).float()
        s += x[jc] * v
        c += v
    return s / c.clamp_min(1.0)


@torch.no_grad()
def refi_anomaly_scores(test_patches: torch.Tensor, bank: torch.Tensor,
                        scaler: RefiScaler, k_neighbors: int = 2,
                        top_k: int = 3, refi_std: torch.Tensor = None,
                        channel_agg: str = 'mean') -> np.ndarray:
    """
    Per-patch anomaly score in REFI space: mean Euclidean distance to the
    top-k nearest NORMAL REFI prototypes. A patch whose relational fingerprint
    is unlike anything seen in normal data (spike / shift / variance / break)
    scores high — this is the zero-shot anomaly-type signal.

    refi_std : optional precomputed (Nt, 5) standardized REFI (see compute_refi_std)
               to avoid recomputing compute_refi_batch on the same patches.
    """
    if refi_std is None:
        refi = compute_refi_batch(test_patches, k_neighbors=k_neighbors,
                                  channel_agg=channel_agg)
        refi_std = scaler.transform(refi)                      # (Nt, 5)

    d = torch.cdist(refi_std, bank.to(refi_std.device), p=2)   # (Nt, M)

    kk = min(top_k, d.size(1))
    topk, _ = torch.topk(d, k=kk, dim=1, largest=False)
    return topk.mean(dim=1).cpu().numpy()
