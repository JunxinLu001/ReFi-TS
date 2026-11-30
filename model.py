import torch
import torch.nn as nn
from utils.utils import RevIN1d


class PatchEncoder(nn.Module):
    def __init__(self, in_channels=1, projection_dim=256, layers=[128, 256, 128, 64],
                 kss=[7, 5, 3, 3],
                 use_revin: bool = True,
                 revin_affine: bool = False,
                 revin_eps: float = 1e-5,
                 revin_min_sigma: float = 1e-5,
                 refi_dim: int = 5,
                 n_modes: int = 10,
                 descriptor_mode: str = 'raw',
                 ):
        super(PatchEncoder, self).__init__()
        assert descriptor_mode in ('raw', 'proj'), \
            f"descriptor_mode must be 'raw' or 'proj', got {descriptor_mode!r}"
        self.descriptor_mode = descriptor_mode
        self.layers = layers
        self.kss = kss
        self.projection_dim = projection_dim

        # RevIN
        self.revin = None
        if use_revin:
            self.revin = RevIN1d(num_channels=in_channels,
                                 eps=revin_eps,
                                 min_sigma=revin_min_sigma,
                                 affine=revin_affine)

        #  Conv blocks
        self.convblocks = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(layers[i - 1] if i > 0 else in_channels, self.layers[i],
                          kernel_size=self.kss[i], stride=1, padding=self.kss[i] // 2, bias=False),
                nn.BatchNorm1d(self.layers[i]),
                nn.ReLU(inplace=True)
            ) for i in range(len(self.layers))
        ])

        # Heads
        self.projection_head = nn.Sequential(
            nn.Linear(self.layers[-1], self.projection_dim),
            nn.ReLU(),
            nn.Linear(self.projection_dim, self.projection_dim)
        )

        D = self.layers[-1]
        self.n_modes = n_modes
        desc_dim = refi_dim if descriptor_mode == 'raw' else D
        self.comparator = nn.Sequential(
            nn.Linear(D + desc_dim, D),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(D, 1)
        )
        self.register_buffer('class_centers', torch.zeros(n_modes, refi_dim))
        self.register_buffer('n_active_modes', torch.tensor(0, dtype=torch.long))
        self.register_buffer('refi_snr_weights', torch.ones(refi_dim))

        # Mode-Conditional hyperspheres
        self.register_buffer('svdd_centers',
                             torch.zeros(n_modes, D))
        self.register_buffer('svdd_radii',
                             torch.ones(n_modes))  # SNR weights per REFI dimension

        self.refi_dim = refi_dim
        self._ctx_dim = 2  # d1, d2
        self._str_dim = refi_dim - 2  # d3, d4, d5 (=3 for refi_dim=5)
        D = self.layers[-1]
        self.contextual_proj = nn.Sequential(
            nn.Linear(self._ctx_dim, D),
            nn.ReLU(),
            nn.Linear(D, D)
        )
        self.structural_proj = nn.Sequential(
            nn.Linear(self._str_dim, D),
            nn.ReLU(),
            nn.Linear(D, D)
        )
        self.ctx_norm = nn.LayerNorm(D)
        self.str_norm = nn.LayerNorm(D)
        self.refi_gate = nn.Linear(2 * D, D)

    def _conv_features(self, x):
        if self.revin is not None:
            x = self.revin.norm(x)
        for block in self.convblocks:
            x = block(x)
        return x  # (N, D, L)

    def embedding(self, x):
        feat = self._conv_features(x)  # (N, D, L)
        return feat.mean(dim=2)

    def projection(self, h):
        return self.projection_head(h)

    def semantic(self, refi, return_gate=False):
        ctx = refi[:, :self._ctx_dim]  # (N, 2)  d1,d2
        stru = refi[:, self._ctx_dim:]  # (N, 3)  d3,d4,d5
        z_ctx = self.ctx_norm(self.contextual_proj(ctx))
        z_str = self.str_norm(self.structural_proj(stru))
        g = torch.sigmoid(self.refi_gate(torch.cat([z_ctx, z_str], dim=1)))
        z = g * z_ctx + (1.0 - g) * z_str
        if return_gate:
            return z, g
        return z

    def mode_descriptors(self):
        k = int(self.n_active_modes.item())
        k = k if k > 0 else self.class_centers.size(0)
        centres = self.class_centers[:k]  # (K, refi_dim) fixed
        if self.descriptor_mode == 'proj':
            return self.semantic(centres)  # (K, D)
        return centres

    def class_relevance(self, h, descriptors=None):
        if descriptors is None:
            descriptors = self.mode_descriptors()  # (K, D) or (K, refi_dim)
        N = h.size(0)
        K = descriptors.size(0)
        h_exp = h.unsqueeze(1).expand(N, K, h.size(1))  # (N, K, D)
        s_exp = descriptors.unsqueeze(0).expand(N, K, descriptors.size(1))  # (N, K, refi_dim)
        pair = torch.cat([h_exp, s_exp], dim=2)  # (N, K, D+refi_dim)
        scores = self.comparator(pair).squeeze(-1)  # (N, K)
        return scores
