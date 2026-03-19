"""
CMSFA v3-final-r2: Cross-Modal Selective Frequency Attention

Complete fix history:
  v1 → v2:  Removed 32K token cross-attention, added FFT
  v2 → v3:  W-dim freq fix, true per-band, identity-preserving delta,
             unit phase, scale range (0.7,1.3), GroupNorm auto-groups
  v3 → r1:  Path A = bare Conv3d (≡ baseline), eps fixed to 1e-6 for fp32 FFT,
             cross_mlp forced fp32 under AMP
  r1 → r2:  autocast device-agnostic, cache key includes K,
             EPS_FFT unified across all usages

Interface (same as PatchEmbedding):
    Input:  (B, M, D, H, W)
    Output: (B, N, C)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def _get_gn_groups(channels, max_groups=8):
    """Find largest divisible group count for GroupNorm."""
    for g in range(min(max_groups, channels), 0, -1):
        if channels % g == 0:
            return g
    return 1


class CMSFA(nn.Module):
    """
    Cross-Modal Selective Frequency Attention

    Replaces self.embed_1 in MixVisionTransformer.

    Architecture:
        Path A (safety net):  bare Conv3d(M→C)  [≡ baseline PatchEmbedding conv]
        Path B (enhancement): Per-modality Conv3d(1→C) + GN + GELU
                               → FreqBandCrossModalFusion
                               → RegionalSpatialGate
                               → 1x1 blend
        Fusion: PathA + α·(PathB − PathA),  α = sigmoid(learnable), init ≈ 0.12
        Output: flatten → LayerNorm [≡ baseline PatchEmbedding norm]

    When α → 0:  output ≡ Conv3d(x) → flatten → LayerNorm
                 = baseline PatchEmbedding (numerically identical)
    """

    def __init__(self, in_channel=4, embed_dim=32,
                 kernel_size=7, stride=4, padding=3,
                 num_freq_bands=3, region_size=4):
        super().__init__()
        self.M = in_channel
        self.C = embed_dim
        self.num_freq_bands = num_freq_bands
        self.region_size = region_size

        gn_groups = _get_gn_groups(embed_dim)

        # ====== Path A: bare Conv3d — STRICTLY ≡ baseline ======
        self.joint_embed = nn.Conv3d(
            in_channel, embed_dim, kernel_size, stride, padding
        )

        # ====== Path B: Per-modality embedding ======
        self.modal_embeds = nn.ModuleList([
            nn.Sequential(
                nn.Conv3d(1, embed_dim, kernel_size, stride, padding),
                nn.GroupNorm(gn_groups, embed_dim),
                nn.GELU(),
            )
            for _ in range(in_channel)
        ])

        # ====== Frequency-domain Cross-Modal Fusion ======
        self.freq_cross = FreqBandCrossModalFusion(
            embed_dim=embed_dim,
            num_modalities=in_channel,
            num_freq_bands=num_freq_bands,
        )

        # ====== Regional Spatial Gate ======
        self.spatial_gate = RegionalSpatialGate(
            embed_dim=embed_dim,
            num_modalities=in_channel,
            region_size=region_size,
        )

        # ====== Blend M modalities → C channels ======
        self.blend = nn.Sequential(
            nn.Conv3d(embed_dim * in_channel, embed_dim, kernel_size=1, bias=False),
            nn.GroupNorm(gn_groups, embed_dim),
            nn.GELU(),
        )

        # ====== Residual weight: sigmoid(-2) ≈ 0.12 ======
        self.alpha = nn.Parameter(torch.tensor(-2.0))

        # ====== Output LayerNorm ≡ baseline PatchEmbedding.norm ======
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        """
        Args:   x: (B, M, D, H, W)
        Returns:   (B, N, C)
        """
        B = x.shape[0]

        # ---- Path A: bare joint conv ----
        x_joint = self.joint_embed(x)  # (B, C, D', H', W')

        # ---- Path B ----
        modal_feats = []
        for i in range(self.M):
            fi = self.modal_embeds[i](x[:, i:i + 1])
            modal_feats.append(fi)

        freq_enhanced = self.freq_cross(modal_feats)
        gated = self.spatial_gate(freq_enhanced)
        x_cross = self.blend(gated)

        # ---- Residual fusion ----
        alpha = torch.sigmoid(self.alpha)
        out = x_joint + alpha * (x_cross - x_joint)

        # ---- Flatten + LayerNorm ----
        out = out.flatten(2).transpose(1, 2)
        out = self.norm(out)
        return out


class FreqBandCrossModalFusion(nn.Module):
    """
    True per-band frequency-selective cross-modal fusion.

    All FFT-domain ops forced to fp32. eps = EPS_FFT = 1e-6 (fixed).
    cross_mlp forced fp32 under AMP to prevent precision loss in scales.

    Identity-preserving: scale=1 → delta=0 → output=input exactly.
    """

    # Single eps for all fp32 FFT-domain operations
    EPS_FFT = 1e-6

    def __init__(self, embed_dim, num_modalities, num_freq_bands=3):
        super().__init__()
        self.C = embed_dim
        self.M = num_modalities
        self.K = num_freq_bands

        stat_dim = embed_dim * num_freq_bands * num_modalities
        out_dim = embed_dim * num_freq_bands * num_modalities

        self.cross_mlp = nn.Sequential(
            nn.Linear(stat_dim, stat_dim // 4),
            nn.GELU(),
            nn.Linear(stat_dim // 4, out_dim),
        )

        # Cache: (D, H, W, K, device_str) → list of K fp32 masks
        self._freq_mask_cache = {}

    def _get_freq_band_masks(self, D, H, W, device):
        """
        Create K radial frequency band masks.
        Always fp32. Cached per (D, H, W, K, device).
        """
        cache_key = (D, H, W, self.K, str(device))
        if cache_key in self._freq_mask_cache:
            return self._freq_mask_cache[cache_key]

        freq_d = torch.fft.fftfreq(D, device=device)
        freq_h = torch.fft.fftfreq(H, device=device)
        freq_w = torch.fft.rfftfreq(W, device=device)

        fd, fh, fw = torch.meshgrid(freq_d, freq_h, freq_w, indexing='ij')
        freq_dist = torch.sqrt(fd ** 2 + fh ** 2 + fw ** 2)

        max_dist = freq_dist.max().item() + self.EPS_FFT
        band_edges = torch.linspace(0, max_dist, self.K + 1, device=device)

        masks = []
        for b in range(self.K):
            if b == self.K - 1:
                mask = (freq_dist >= band_edges[b]).float()
            else:
                mask = ((freq_dist >= band_edges[b]) &
                        (freq_dist < band_edges[b + 1])).float()
            masks.append(mask)

        self._freq_mask_cache[cache_key] = masks
        return masks

    def forward(self, modal_feats):
        """
        Args:
            modal_feats: list of (B, C, D', H', W'), length = M
        Returns:
            enhanced: list of (B, C, D', H', W'), length = M, same dtype as input
        """
        B, C, D, H, W = modal_feats[0].shape
        input_dtype = modal_feats[0].dtype
        eps = self.EPS_FFT

        # ── Step 1: FFT (forced fp32) → amplitude + unit phase ──
        amps = []
        units = []
        for fi in modal_feats:
            fi_fp32 = fi.float()
            fi_fft = torch.fft.rfftn(fi_fp32, dim=(-3, -2, -1), norm='ortho')
            amp = fi_fft.abs()
            amps.append(amp)
            units.append(fi_fft / (amp + eps))

        # ── Step 2: Per-band statistics (all fp32) ──
        band_masks = self._get_freq_band_masks(D, H, W, modal_feats[0].device)

        all_stats = []
        for i in range(self.M):
            for k in range(self.K):
                mask = band_masks[k].unsqueeze(0).unsqueeze(0)
                denom = mask.sum() + eps
                band_energy = (amps[i] * mask).sum(dim=(-3, -2, -1)) / denom
                all_stats.append(band_energy)

        all_stats = torch.cat(all_stats, dim=-1)  # (B, M*K*C), fp32

        # ── Step 3: Cross-modal MLP → scales (forced fp32 under AMP) ──
        if torch.is_autocast_enabled():
            with torch.autocast(
                device_type=all_stats.device.type, enabled=False
            ):
                raw_scales = self.cross_mlp(all_stats.float())
        else:
            raw_scales = self.cross_mlp(all_stats)

        raw_scales = raw_scales.reshape(B, self.M, self.K, C)
        scales = 1.0 + 0.3 * torch.tanh(raw_scales)

        # ── Step 4: Per-band delta → IFFT ──
        enhanced = []
        for i in range(self.M):
            delta_fft = torch.zeros_like(units[i])

            for k in range(self.K):
                mask = band_masks[k][None, None, ...]
                scale_k = scales[:, i, k, :, None, None, None]
                band_delta = (scale_k - 1.0) * amps[i] * mask
                delta_fft = delta_fft + band_delta * units[i]

            delta_spatial = torch.fft.irfftn(
                delta_fft, s=(D, H, W), dim=(-3, -2, -1), norm='ortho'
            )
            delta_spatial = delta_spatial.to(dtype=input_dtype)
            fi_new = modal_feats[i] + delta_spatial
            enhanced.append(fi_new)

        return enhanced


class RegionalSpatialGate(nn.Module):
    """
    Adaptive region-wise spatial gating via coarse R×R×R grid pooling,
    per-region MLP + softmax, and trilinear upsampling.
    """

    def __init__(self, embed_dim, num_modalities, region_size=4):
        super().__init__()
        self.M = num_modalities
        self.C = embed_dim
        self.region_size = region_size

        self.gate_mlp = nn.Sequential(
            nn.Linear(embed_dim * num_modalities, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, num_modalities),
            nn.Softmax(dim=-1),
        )

    def forward(self, modal_feats):
        B, C, D, H, W = modal_feats[0].shape
        R = self.region_size

        region_feats = []
        for fi in modal_feats:
            ri = F.adaptive_avg_pool3d(fi, R)
            ri = ri.flatten(2).transpose(1, 2)
            region_feats.append(ri)

        region_concat = torch.cat(region_feats, dim=-1)
        gates = self.gate_mlp(region_concat)
        gates = gates.transpose(1, 2).reshape(B, self.M, R, R, R)
        gates = F.interpolate(
            gates, size=(D, H, W), mode='trilinear', align_corners=False
        )

        gated_parts = []
        for i in range(self.M):
            gi = gates[:, i:i + 1]
            gated_parts.append(modal_feats[i] * gi)

        return torch.cat(gated_parts, dim=1)