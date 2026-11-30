import copy, math
import numpy as np
from tqdm import tqdm
from utils.utils import *
from utils.refi import compute_refi_batch, RefiScaler


def pseudo_normal_augmentation(x,
                               jitter_std=0.005,
                               drift_std=0.005):
    """
    Conservative pseudo-normal augmentation for time-series.
    Simulates sensor noise and slow operating drift.
    """
    x_aug = x.clone()

    # small measurement noise
    noise = torch.randn_like(x_aug)
    sigma = x_aug.std(dim=-1, keepdim=True).clamp_min(1e-6)
    x_aug = x_aug + noise * sigma * jitter_std

    # smooth drift
    B, C, L = x_aug.shape
    drift = torch.randn(B, C, 1, device=x_aug.device)
    drift = F.interpolate(
        drift,
        size=L,
        mode="linear",
        align_corners=False
    )

    x_aug = x_aug + drift * sigma * drift_std

    return x_aug


def mixup_augmentation(x, alpha=0.2):
    """
    Mixup augmentation for time-series patches.
    Mixes pairs of normal samples to generate diverse training data.

    Args:
        x: input tensor (B, C, L)
        alpha: Beta distribution parameter for mixup ratio

    Returns:
        mixed samples (B, C, L)
    """
    B = x.size(0)
    if B < 2:
        return x

    # Sample mixing ratios from Beta distribution
    lam = torch.from_numpy(
        np.random.beta(alpha, alpha, size=B)
    ).float().to(x.device)

    # Reshape for broadcasting: (B, 1, 1)
    lam = lam.view(B, 1, 1)

    # Random shuffle for pairing
    indices = torch.randperm(B, device=x.device)

    # Mix: x_mixed = λ * x + (1-λ) * x_shuffled
    x_mixed = lam * x + (1 - lam) * x[indices]

    return x_mixed


def train_model(model, train_loader, train_patches, device, num_iter=200,
                lr=1e-4,
                lambda_semantic=0.5, refi_neighbors=2, semantic_temp=0.2,
                refi_channel_agg='mean',
                lambda_class=0.5, cls_temp=0.1, assign_temp=1.0, n_modes=10,
                lambda_svdd=0.01,lambda_argument=1,
                svdd_center_momentum=0.9,
                svdd_radius_weight=0.05,
                mode_svdd=True,
                initial_temperature=1.0,
                final_temperature=0.1,
                hard_negative_ratio=0.3,
                use_mixup=True,
                mixup_alpha=0.2,
                mixup_prob=0.5,
                label_smoothing=0.1):
    initial_lr = lr
    final_lr = lr / 10

    use_semantic = lambda_semantic is not None and lambda_semantic > 0.0
    use_class = lambda_class is not None and lambda_class > 0.0
    need_refi = use_semantic or use_class
    _refi_scaler = None
    refi_all = None
    total_patches = 0
    soft_targets = None
    if need_refi:
        _refi = compute_refi_batch(train_patches.to(device), k_neighbors=refi_neighbors,
                                   channel_agg=refi_channel_agg)  # 计算 fingerprints
        _refi_scaler = RefiScaler.fit(_refi)
        refi_all = _refi_scaler.transform(_refi).to(device)  # (N, 5)
        total_patches = refi_all.size(0)  # total patches本质上应该和原始patches个数一致

    if use_class:
        from sklearn.cluster import MiniBatchKMeans
        _refi_np = refi_all.detach().cpu().numpy()
        k_eff = max(1, min(int(n_modes), total_patches))
        mbk = MiniBatchKMeans(n_clusters=k_eff, init='k-means++', random_state=42,
                              batch_size=max(8192, k_eff), max_iter=100, n_init=1,
                              reassignment_ratio=0.01)
        mbk.fit(_refi_np)  # cluster REFI into k_eff modes
        _centres = torch.tensor(mbk.cluster_centers_, dtype=torch.float32)  # (k_eff, 5)
        model.class_centers[:k_eff] = _centres.to(model.class_centers.device)
        model.n_active_modes.fill_(k_eff)
        _c = _centres.to(device)  # (K, 5)
        _d2 = torch.cdist(refi_all, _c, p=2).pow(2)  # (N, K) sq. dist
        soft_targets = F.softmax(-_d2 / max(assign_temp, 1e-6), dim=1)  # (N, K)

    def cosine_annealed_lr(iteration):
        t = min(iteration, num_iter)
        cosine_factor = 0.5 * (1 + math.cos(math.pi * t / num_iter))
        return final_lr + (initial_lr - final_lr) * cosine_factor

    def cosine_annealed_temperature(iteration):
        t = min(iteration, num_iter)
        cosine_factor = 0.5 * (1 + math.cos(math.pi * t / num_iter))
        return final_temperature + (initial_temperature - final_temperature) * cosine_factor

    optimizer = torch.optim.AdamW(model.parameters(), lr=initial_lr, weight_decay=1e-4)

    with torch.no_grad():
        init_x = []
        init_idx = []
        for init_batch, init_indexes in train_loader:
            init_batch = init_batch.to(device, non_blocking=True)
            init_x.append(model.embedding(init_batch))
            init_idx.append(init_indexes.squeeze().cpu())
            if len(init_x) >= 20:
                break

        init_h = torch.cat(init_x, dim=0)

        if mode_svdd and use_class and soft_targets is not None:
            init_mode = torch.argmax(
                soft_targets[torch.cat(init_idx).to(device)],
                dim=1
            )

            K = int(model.n_active_modes.item())
            svdd_centers = []
            svdd_radii = []

            for k in range(K):
                hk = init_h[init_mode == k]

                if hk.size(0) > 5:
                    center_k = hk.mean(dim=0)
                    dist_k = torch.sqrt(
                        torch.sum(
                            (hk - center_k) ** 2,
                            dim=1
                        ) + 1e-8
                    )
                    radius_k = torch.quantile(dist_k, 0.95)
                else:
                    center_k = init_h.mean(dim=0)
                    radius_k = torch.tensor(1.0, device=device)

                svdd_centers.append(center_k)
                svdd_radii.append(radius_k)

            svdd_centers = torch.stack(svdd_centers)
            svdd_radii = torch.stack(svdd_radii)

        else:
            svdd_centers = init_h.mean(dim=0, keepdim=True)
            svdd_radii = torch.tensor(
                [1.0],
                device=device
            )

    iteration_count = 0
    best_loss = float('inf')
    best_model_wts = copy.deepcopy(model.state_dict())

    print("    [Training Info]")
    pbar = tqdm(total=num_iter, desc="    >> Training", ncols=80)

    model.train()
    while iteration_count < num_iter:
        for batch_data, batch_indexes in train_loader:
            if iteration_count >= num_iter:
                break

            iteration_count += 1

            # Update LR and Temperature
            lr = cosine_annealed_lr(iteration_count)
            for param_group in optimizer.param_groups:
                param_group['lr'] = lr

            temperature = cosine_annealed_temperature(iteration_count)

            batch_data = batch_data.to(device, non_blocking=True)
            batch_indexes = batch_indexes.squeeze()  # (M,)
            anchors = batch_data
            M = batch_data.shape[0]
            mu = 10
            total_len = len(train_patches)

            # Pseudo Normal Augmentation:
            # Generate positive samples by weak normal-preserving perturbation.
            positives = pseudo_normal_augmentation(
                anchors
            ).to(device, non_blocking=True)

            # Mixup augmentation: randomly mix anchor pairs
            if use_mixup and np.random.rand() < mixup_prob:
                anchors = mixup_augmentation(anchors, alpha=mixup_alpha)

            all_patches = torch.cat([anchors, positives], dim=0)
            all_embeddings = model.embedding(all_patches)

            h_anchors = all_embeddings[:M]
            h_pos = all_embeddings[M:2 * M]

            # Projection for contrastive learning
            z_anchor = model.projection(h_anchors)
            z_pos = model.projection(h_pos)

            z_anchor = F.normalize(z_anchor, dim=1)
            z_pos = F.normalize(z_pos, dim=1)

            # InfoNCE with optimized Hard Negative Mining
            logits = torch.matmul(z_anchor, z_pos.T) / temperature  # (M, M)
            targets = torch.arange(M, device=device)

            if hard_negative_ratio > 0 and M > 1:
                with torch.no_grad():
                    # Extract off-diagonal (negative) logits efficiently
                    neg_mask = ~torch.eye(M, dtype=torch.bool, device=device)
                    neg_logits = logits.masked_select(neg_mask).view(M, M - 1)

                    # Select top-k hardest negatives
                    k_hard = max(1, int((M - 1) * hard_negative_ratio))
                    hard_neg_logits, _ = torch.topk(neg_logits, k_hard, dim=1)

                    # Positive logits (diagonal)
                    pos_logits = logits.diagonal().unsqueeze(1)

                    # Reconstruct logits: [positive, hard_negatives]
                    logits_hard = torch.cat([pos_logits, hard_neg_logits], dim=1)
                    targets_hard = torch.zeros(M, dtype=torch.long, device=device)

                contrastive_loss = F.cross_entropy(
                    logits_hard,
                    targets_hard,
                    label_smoothing=label_smoothing
                )
            else:
                contrastive_loss = F.cross_entropy(
                    logits,
                    targets,
                    label_smoothing=label_smoothing
                )

            if use_class and M > 0:
                cls_scores = model.class_relevance(h_anchors) / cls_temp
            else:
                cls_scores = None

            if mode_svdd and use_class and cls_scores is not None:

                mode_prob = F.softmax(
                    cls_scores.detach() / max(cls_temp, 1e-6),
                    dim=1
                )   # (B, K)

                svdd_dist = torch.cdist(
                    h_anchors,
                    svdd_centers.detach(),
                    p=2
                )   # (B,K)

                # hypersphere violation
                violation = torch.relu(
                    svdd_dist -
                    svdd_radii.detach().unsqueeze(0)
                )

                # weighted by soft mode probabilities
                svdd_loss = torch.sum(
                    mode_prob * violation.pow(2),
                    dim=1
                ).mean()

            else:

                svdd_dist = torch.sqrt(
                    torch.sum(
                        (h_anchors - svdd_centers[0].detach()) ** 2,
                        dim=1
                    ) + 1e-8
                )

                svdd_loss = torch.mean(
                    torch.relu(
                        svdd_dist - svdd_radii[0].detach()
                    ) ** 2
                )

            if use_class and M > 0:
                cls_idx = batch_indexes.reshape(-1).to(device).clamp_(0, total_patches - 1)
                cls_tgt = soft_targets[cls_idx]  # (M, K) soft distribution
                if cls_scores is None:
                    cls_scores = model.class_relevance(h_anchors) / cls_temp  # (M, K) relevance
                cls_logp = F.log_softmax(cls_scores, dim=1)  # (M, K)
                class_loss = -(cls_tgt * cls_logp).sum(dim=1).mean()  # soft CE
            else:
                class_loss = torch.tensor(0.0, device=device)

            if use_semantic and M > 1:
                s_idx = batch_indexes.reshape(-1).to(device).clamp_(0, total_patches - 1)
                s_refi = refi_all[s_idx]
                s_proj = model.semantic(s_refi)
                z_h = F.normalize(h_anchors, dim=1)
                z_s = F.normalize(s_proj, dim=1)
                logits = (z_h @ z_s.T) / semantic_temp
                tgt = torch.arange(M, device=device)
                semantic_loss = 0.5 * (F.cross_entropy(logits, tgt)
                                       + F.cross_entropy(logits.T, tgt))
            else:
                semantic_loss = torch.tensor(0.0, device=device)

            _lam_sem = lambda_semantic if (lambda_semantic is not None) else 0.0
            _lam_cls = lambda_class if (lambda_class is not None) else 0.0
            final_loss = (
                    lambda_argument * contrastive_loss
                    + _lam_cls * class_loss
                    + _lam_sem * semantic_loss
                    + lambda_svdd * svdd_loss
            )

            optimizer.zero_grad(set_to_none=True)
            final_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            # momentum update of mode-conditional hypersphere centers and radii
            with torch.no_grad():
                if mode_svdd and use_class and cls_scores is not None:
                    update_mode_idx = torch.argmax(
                        cls_scores.detach(),
                        dim=1
                    )

                    for k in range(svdd_centers.size(0)):
                        mask = update_mode_idx == k
                        if mask.any():
                            hk = h_anchors[mask]
                            batch_center = hk.mean(dim=0)
                            svdd_centers[k].mul_(svdd_center_momentum).add_(
                                batch_center * (1.0 - svdd_center_momentum)
                            )

                            # Update radius: 95th percentile of distances in this mode
                            dist_k = torch.sqrt(
                                torch.sum((hk - svdd_centers[k]) ** 2, dim=1) + 1e-8
                            )
                            radius_k = torch.quantile(dist_k, 0.95)
                            svdd_radii[k].mul_(svdd_center_momentum).add_(
                                radius_k * (1.0 - svdd_center_momentum)
                            )
                else:
                    batch_center = h_anchors.mean(dim=0)
                    svdd_centers[0].mul_(svdd_center_momentum).add_(
                        batch_center * (1.0 - svdd_center_momentum)
                    )

                    # Update global radius
                    dist_all = torch.sqrt(
                        torch.sum((h_anchors - svdd_centers[0]) ** 2, dim=1) + 1e-8
                    )
                    radius_all = torch.quantile(dist_all, 0.95)
                    svdd_radii[0].mul_(svdd_center_momentum).add_(
                        radius_all * (1.0 - svdd_center_momentum)
                    )

            pbar.update(1)

            if final_loss.item() < best_loss:
                best_loss = final_loss.item()
                best_model_wts = copy.deepcopy(model.state_dict())

    pbar.close()
    model.load_state_dict(best_model_wts)
    torch.save(model.state_dict(), 'best_trained_model.pth')

    return _refi_scaler, refi_all, svdd_centers, svdd_radii
