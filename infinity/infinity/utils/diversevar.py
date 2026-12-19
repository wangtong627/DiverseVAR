"""DiverseVAR: training-free diversity enhancement for next-scale (VAR) generators.

Notation follows the paper (Sec. 3.2). Let F be a [S_k, D] feature map of one sample at an early scale k,
F = U diag(sigma_1, ..., sigma_n) V^T its SVD.

  * Soft-Suppression Regularization (SSR), Eq. (ssr), applied to the input of every block chunk:
        sigma_hat   = alpha     * exp(-beta     * sigma)     * sigma
  * Soft-Amplification Regularization (SAR), Eq. (sar), applied to the output of every block chunk:
        sigma_tilde = alpha_hat * exp(+beta_hat * sigma_hat) * sigma_hat

  alpha, beta, alpha_hat, beta_hat > 0. Default (Infinity-2B / 8B): alpha = alpha_hat = 1.0, beta = 0.01,
  beta_hat = 0.001, applied to all 8 block chunks at the 4x4 and 6x6 scales (scale indices 2 and 3).

  Normalized form (used for InfinityStar, Appendix "Extension to Video Generation"): models whose early-scale
  singular values are orders of magnitude larger than Infinity's use sigma / sigma_max in the exponent:
        sigma_hat   = alpha     * exp(-beta     * sigma     / sigma_max)     * sigma
        sigma_tilde = alpha_hat * exp(+beta_hat * sigma_hat / sigma_hat_max) * sigma_hat
"""
from dataclasses import dataclass
from typing import Optional, Tuple

import torch

__all__ = ["DiverseVARConfig", "ssr", "sar", "soft_singular_value_regularization", "add_diversevar_arguments", "config_from_args"]


@dataclass
class DiverseVARConfig:
    """Hyper-parameters of DiverseVAR, named as in the paper.

    scale_indices: 0-based indices into the scale schedule at which SSR / SAR are applied. For Infinity at 1024px
        the schedule is 1, 2, 4, 6, 8, 12, ... so the paper setting l_i in {4, 6} corresponds to (2, 3).
    block_chunks: indices of the block chunks b_i to regularize (None = all chunks, the paper default).
    first_clip_only: video models (InfinityStar) only; regularize the first clip and leave later clips unchanged.
    """
    alpha: float = 1.0          # SSR scale         (alpha in Eq. ssr)
    beta: float = 0.01          # SSR decay rate    (beta in Eq. ssr)
    alpha_hat: float = 1.0      # SAR scale         (alpha_hat in Eq. sar)
    beta_hat: float = 0.001     # SAR growth rate   (beta_hat in Eq. sar)
    scale_indices: Tuple[int, ...] = (2, 3)
    block_chunks: Optional[Tuple[int, ...]] = None
    normalize: bool = False     # use sigma / sigma_max in the exponent
    top_k: Optional[int] = None  # ablation (Appendix, Top-K singular values): regularize only sigma_1..sigma_K
    use_ssr: bool = True
    use_sar: bool = True
    first_clip_only: bool = True

    def active(self, scale_index: int, block_chunk: int) -> bool:
        return scale_index in self.scale_indices and (self.block_chunks is None or block_chunk in self.block_chunks)


def _svd(M: torch.Tensor):
    try:
        return torch.linalg.svd(M, full_matrices=False)
    except RuntimeError:  # cuSOLVER may fail on tiny / ill-conditioned early-scale maps: fall back to CPU LAPACK
        U, S, Vh = torch.linalg.svd(M.double().cpu(), full_matrices=False)
        return U.to(M), S.to(M), Vh.to(M)


def soft_singular_value_regularization(x: torch.Tensor, scale: float, rate: float, normalize: bool = False,
                                       top_k: Optional[int] = None) -> torch.Tensor:
    """Per-sample sigma' = scale * exp(rate * s) * sigma, with s = sigma (or sigma / sigma_max if normalize).

    x: [B, L, C] feature map (B may include the CFG-doubled batch). rate < 0 is SSR, rate > 0 is SAR.
    top_k: if given, only the K largest singular values are modified (all of them by default).
    The SVD is computed in float32 and the result is cast back to the input dtype.
    """
    B = x.shape[0]
    out = []
    for b in range(B):
        M = x[b].to(torch.float32)
        if not torch.isfinite(M).all():  # never propagate NaN/Inf through the reconstruction
            out.append(M)
            continue
        U, S, Vh = _svd(M)
        s = S / S[0].clamp_min(1e-12) if normalize else S
        S_new = scale * torch.exp(rate * s) * S
        if top_k is not None:
            S_new = torch.cat([S_new[:top_k], S[top_k:]])
        out.append((U * S_new.unsqueeze(0)) @ Vh)
    return torch.stack(out, dim=0).to(x.dtype)


def ssr(x: torch.Tensor, alpha: float = 1.0, beta: float = 0.01, normalize: bool = False, top_k: Optional[int] = None) -> torch.Tensor:
    """Soft-Suppression Regularization: sigma_hat = alpha * exp(-beta * sigma) * sigma."""
    return soft_singular_value_regularization(x, alpha, -beta, normalize, top_k)


def sar(x: torch.Tensor, alpha_hat: float = 1.0, beta_hat: float = 0.001, normalize: bool = False, top_k: Optional[int] = None) -> torch.Tensor:
    """Soft-Amplification Regularization: sigma_tilde = alpha_hat * exp(beta_hat * sigma_hat) * sigma_hat."""
    return soft_singular_value_regularization(x, alpha_hat, beta_hat, normalize, top_k)


def add_diversevar_arguments(parser):
    """Command-line flags shared by the inference / evaluation scripts (names follow the paper)."""
    g = parser.add_argument_group("DiverseVAR")
    g.add_argument("--diversevar", type=int, default=0, choices=[0, 1], help="1 = enable DiverseVAR")
    g.add_argument("--dv_alpha", type=float, default=1.0, help="alpha of SSR")
    g.add_argument("--dv_beta", type=float, default=0.01, help="beta of SSR")
    g.add_argument("--dv_alpha_hat", type=float, default=1.0, help="alpha_hat of SAR")
    g.add_argument("--dv_beta_hat", type=float, default=0.001, help="beta_hat of SAR")
    g.add_argument("--dv_scales", type=str, default="2,3", help="0-based scale indices (2,3 = the 4x4 and 6x6 scales)")
    g.add_argument("--dv_blocks", type=str, default="", help="block-chunk indices, empty = all")
    g.add_argument("--dv_normalize", type=int, default=0, choices=[0, 1], help="use sigma / sigma_max in the exponent")
    g.add_argument("--dv_top_k", type=int, default=0, help="ablation: regularize only the K largest singular values (0 = all)")
    g.add_argument("--dv_no_ssr", action="store_true", help="ablation: disable SSR")
    g.add_argument("--dv_no_sar", action="store_true", help="ablation: disable SAR")
    return parser


def config_from_args(args) -> Optional[DiverseVARConfig]:
    if not getattr(args, "diversevar", 0):
        return None
    ints = lambda s: tuple(int(v) for v in s.split(",") if v.strip() != "")
    return DiverseVARConfig(
        alpha=args.dv_alpha, beta=args.dv_beta, alpha_hat=args.dv_alpha_hat, beta_hat=args.dv_beta_hat,
        scale_indices=ints(args.dv_scales), block_chunks=ints(args.dv_blocks) or None,
        normalize=bool(args.dv_normalize), top_k=args.dv_top_k or None, use_ssr=not args.dv_no_ssr, use_sar=not args.dv_no_sar)
