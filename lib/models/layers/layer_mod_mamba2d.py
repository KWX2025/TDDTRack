import math
import torch
import torch.nn as nn
import torch.distributed as dist
from typing import List, Tuple, Optional, Dict, Union

from lib.models.layers.vmamba import (
    cross_scan_fn, cross_merge_fn, selective_scan_fn, LayerNorm, Linear
)


def _softplus_inverse(x: torch.Tensor) -> torch.Tensor:
    return torch.log(torch.expm1(x))


def _init_dt_bias_(p: torch.Tensor, dt_min=1e-3, dt_max=1e-1):
    u = torch.rand_like(p)
    dt = dt_min * (dt_max / dt_min) ** u
    p.data.copy_(_softplus_inverse(dt))


def _init_A_logs_(p: torch.Tensor):
    n = p.shape[1]
    base = torch.log(torch.arange(1, n + 1, device=p.device, dtype=p.dtype))
    p.data.copy_(base.unsqueeze(0).repeat(p.shape[0], 1))


def _rank0_print(msg: str):
    if dist.is_available() and dist.is_initialized():
        if dist.get_rank() == 0:
            print(msg)
    else:
        print(msg)


class SS2D_LMDirParamV2(nn.Module):
    """Lightweight 2D selective scan over a layer-modality grid."""
    def __init__(
        self,
        d_model: int,
        d_state_l: int = 8,
        ssm_ratio_l: float = 1.0,
        d_state_m: int = 4,
        ssm_ratio_m: float = 1.0,
        dt_rank="auto",
        d_conv: int = 1,
        conv_bias: bool = True,
        dropout: float = 0.0,
        bias: bool = False,
        force_fp32: bool = False,
        selective_scan_backend: str = "mamba",
        dt_min: float = 1e-3,
        dt_max: float = 1e-1,
        A_pad_value: float = -1e4,
        out_res_scale: float = 0.1,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.k_group = 4
        self.force_fp32 = force_fp32
        self.backend = selective_scan_backend

        self.d_inner = int(ssm_ratio_l * d_model)
        if dt_rank == "auto":
            self.dt_rank = max(8, math.ceil(self.d_model / 64))
        else:
            self.dt_rank = int(dt_rank)

        self.N_l = int(d_state_l)
        self.N_m = int(d_state_m)
        self.N_max = max(self.N_l, self.N_m)

        self.dt_min = float(dt_min)
        self.dt_max = float(dt_max)
        self.A_pad_value = float(A_pad_value)
        self.out_res_scale = float(out_res_scale)

        self.in_proj = nn.Linear(self.d_model, self.d_inner * 2, bias=bias)
        self.act = nn.SiLU()

        self.with_dconv = (d_conv > 1)
        if self.with_dconv:
            self.conv2d = nn.Conv2d(
                in_channels=self.d_inner,
                out_channels=self.d_inner,
                groups=self.d_inner,
                kernel_size=d_conv,
                padding=(d_conv - 1) // 2,
                bias=conv_bias,
            )

        self.x_proj = Linear(
            self.d_inner,
            self.k_group * (self.dt_rank + self.N_max * 2),
            groups=self.k_group,
            bias=False,
            channel_first=True,
        )

        self.dtW_mod = nn.Parameter(0.02 * torch.randn(2, self.d_inner, self.dt_rank))
        self.dtW_layer = nn.Parameter(0.02 * torch.randn(2, self.d_inner, self.dt_rank))
        self.dt_bias_mod = nn.Parameter(torch.empty(2, self.d_inner))
        self.dt_bias_layer = nn.Parameter(torch.empty(2, self.d_inner))

        self.A_logs_mod = nn.Parameter(torch.empty(2 * self.d_inner, self.N_m))
        self.A_logs_layer = nn.Parameter(torch.empty(2 * self.d_inner, self.N_l))

        self.Ds_mod = nn.Parameter(torch.ones(2 * self.d_inner))
        self.Ds_layer = nn.Parameter(torch.ones(2 * self.d_inner))

        self.dir_mix = nn.Parameter(torch.zeros(4, 1, 1))

        self.out_norm = nn.LayerNorm(self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=bias)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        _init_dt_bias_(self.dt_bias_mod, self.dt_min, self.dt_max)
        _init_dt_bias_(self.dt_bias_layer, self.dt_min, self.dt_max)
        _init_A_logs_(self.A_logs_mod)
        _init_A_logs_(self.A_logs_layer)

    def _selective_scan(self, u, delta, A, B, C, D, delta_bias):
        return selective_scan_fn(
            u, delta, A, B, C, D,
            delta_bias=delta_bias,
            delta_softplus=True,
            oflex=True,
            backend=self.backend,
        )

    def _pad_A(self, A_logs: torch.Tensor, N: int) -> torch.Tensor:
        A = -A_logs.float().exp()
        if N < self.N_max:
            pad = A.new_full((A.shape[0], self.N_max - N), self.A_pad_value)
            A = torch.cat([A, pad], dim=1)
        return A

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        assert C == self.d_model
        Lseq = H * W

        x_in = x.permute(0, 2, 3, 1).contiguous()
        x_in = self.in_proj(x_in)
        x_in, z = x_in.chunk(2, dim=-1)
        z = self.act(z)

        x_feat = x_in.permute(0, 3, 1, 2).contiguous()
        if self.with_dconv:
            x_feat = self.conv2d(x_feat)
        x_feat = self.act(x_feat)

        xs = cross_scan_fn(x_feat, in_channel_first=True, out_channel_first=True, scans=0)
        x_dbl = self.x_proj(xs.reshape(B, -1, Lseq))
        x_dbl = x_dbl.view(B, 4, -1, Lseq)
        dts, Bs, Cs = torch.split(x_dbl, [self.dt_rank, self.N_max, self.N_max], dim=2)

        if (self.N_m < self.N_max) or (self.N_l < self.N_max):
            mask = Bs.new_zeros((1, 4, self.N_max, 1))
            mask[:, 0, :self.N_m, :] = 1
            mask[:, 2, :self.N_m, :] = 1
            mask[:, 1, :self.N_l, :] = 1
            mask[:, 3, :self.N_l, :] = 1
            Bs = Bs * mask
            Cs = Cs * mask

        mix4 = torch.sigmoid(self.dir_mix).view(4)

        dtW_mod_full = torch.stack(
            [self.dtW_mod[0], self.dtW_mod[0], self.dtW_mod[1], self.dtW_mod[1]], dim=0
        )
        dtW_lay_full = torch.stack(
            [self.dtW_layer[0], self.dtW_layer[0], self.dtW_layer[1], self.dtW_layer[1]], dim=0
        )
        dtW = (1.0 - mix4).view(4, 1, 1) * dtW_mod_full + mix4.view(4, 1, 1) * dtW_lay_full
        dts = torch.einsum("b k r l, k d r -> b k d l", dts, dtW)

        A_mod = self._pad_A(self.A_logs_mod, self.N_m)
        A_layer = self._pad_A(self.A_logs_layer, self.N_l)

        A_mod_full = torch.cat(
            [A_mod[:self.d_inner], A_mod[:self.d_inner], A_mod[self.d_inner:], A_mod[self.d_inner:]], dim=0
        )
        A_lay_full = torch.cat(
            [A_layer[:self.d_inner], A_layer[:self.d_inner], A_layer[self.d_inner:], A_layer[self.d_inner:]], dim=0
        )
        mixA = mix4.repeat_interleave(self.d_inner).unsqueeze(1)
        A = (1.0 - mixA) * A_mod_full + mixA * A_lay_full

        D_mod_full = torch.cat(
            [self.Ds_mod[:self.d_inner], self.Ds_mod[:self.d_inner], self.Ds_mod[self.d_inner:], self.Ds_mod[self.d_inner:]], dim=0
        )
        D_lay_full = torch.cat(
            [self.Ds_layer[:self.d_inner], self.Ds_layer[:self.d_inner], self.Ds_layer[self.d_inner:], self.Ds_layer[self.d_inner:]], dim=0
        )
        b_mod_full = torch.cat(
            [self.dt_bias_mod[0], self.dt_bias_mod[0], self.dt_bias_mod[1], self.dt_bias_mod[1]], dim=0
        )
        b_lay_full = torch.cat(
            [self.dt_bias_layer[0], self.dt_bias_layer[0], self.dt_bias_layer[1], self.dt_bias_layer[1]], dim=0
        )
        mixD = mix4.repeat_interleave(self.d_inner)
        D = ((1.0 - mixD) * D_mod_full + mixD * D_lay_full)
        dt_bias = ((1.0 - mixD) * b_mod_full + mixD * b_lay_full)

        xs_flat = xs.reshape(B, -1, Lseq)
        dts_flat = dts.reshape(B, -1, Lseq)
        if self.force_fp32:
            xs_flat = xs_flat.float()
            dts_flat = dts_flat.float()
            Bs = Bs.float()
            Cs = Cs.float()
            A = A.float()
            D = D.float()
            dt_bias = dt_bias.float()

        ys = self._selective_scan(xs_flat, dts_flat, A, Bs, Cs, D, dt_bias)
        ys = ys.view(B, 4, self.d_inner, H, W)
        y = cross_merge_fn(ys, in_channel_first=True, out_channel_first=True, scans=0)
        y = y.view(B, self.d_inner, H, W)

        y = y.permute(0, 2, 3, 1).contiguous()
        y_norm = self.out_norm(y)
        y = y_norm * z + self.out_res_scale * y
        y = self.dropout(self.out_proj(y))
        y = y.permute(0, 3, 1, 2).contiguous()
        return y


class LayerModMamba2D(nn.Module):
    """True 2D layer-modality Mamba with non-competitive residual layer mixer."""
    def __init__(
        self,
        dim: int,
        max_layers: int = 12,
        d_state_l: int = 8,
        ssm_ratio_l: float = 1.0,
        d_state_m: int = 4,
        ssm_ratio_m: float = 1.0,
        dt_rank="auto",
        d_conv: int = 1,
        agg: str = "residual_mixer",
        use_cross_calib: bool = False,
        calib_token_wise: bool = False,
        calib_hidden_ratio: float = 0.25,
        calib_scale_init: float = 0.02,
        output_mode: str = "delta",
        selective_scan_backend: str = "mamba",
        force_fp32: bool = False,
        print_every: int = 200,
        print_first_k: int = 5,
    ):
        super().__init__()
        assert agg in ["residual_mixer", "mean", "sum"]
        assert output_mode in ["delta", "feature"]
        self.dim = int(dim)
        self.max_layers = int(max_layers)
        self.agg = agg
        self.output_mode = output_mode
        self.use_cross_calib = bool(use_cross_calib)
        self.calib_token_wise = bool(calib_token_wise)

        self.print_every = int(print_every)
        self.print_first_k = int(print_first_k)

        self.mamba2d = SS2D_LMDirParamV2(
            d_model=dim,
            d_state_l=d_state_l,
            ssm_ratio_l=ssm_ratio_l,
            d_state_m=d_state_m,
            ssm_ratio_m=ssm_ratio_m,
            dt_rank=dt_rank,
            d_conv=d_conv,
            dropout=0.0,
            selective_scan_backend=selective_scan_backend,
            force_fp32=force_fp32,
        )

        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.base_norm = nn.LayerNorm(dim)
        self.delta_norm = nn.LayerNorm(dim)
        self.out_norm = nn.LayerNorm(dim)

        self.beta = nn.Parameter(torch.tensor(-2.2))  # sigmoid ~= 0.10

        self.layer_emb = nn.Parameter(torch.zeros(max_layers, dim))
        self.mod_emb = nn.Parameter(torch.zeros(2, dim))

        hidden = max(dim // 4, 16)
        self.shared_layer_mixer = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )

        if self.use_cross_calib:
            calib_hidden = max(16, int(dim * calib_hidden_ratio))
            self.rgb_from_tir = nn.Sequential(
                nn.Linear(dim, calib_hidden),
                nn.GELU(),
                nn.Linear(calib_hidden, dim),
            )
            self.tir_from_rgb = nn.Sequential(
                nn.Linear(dim, calib_hidden),
                nn.GELU(),
                nn.Linear(calib_hidden, dim),
            )
            self.calib_gamma = nn.Parameter(torch.tensor(calib_scale_init))
        else:
            self.rgb_from_tir = None
            self.tir_from_rgb = None
            self.calib_gamma = None

        self.register_buffer("_fwd_count", torch.zeros((), dtype=torch.long), persistent=False)
        self._aux_losses: Dict[str, torch.Tensor] = {}

    def _should_print(self, fwd_idx: int) -> bool:
        if fwd_idx <= self.print_first_k:
            return True
        if self.print_every <= 0:
            return False
        return (fwd_idx % self.print_every) == 0

    def get_aux_losses(self) -> Dict[str, torch.Tensor]:
        dev = self._fwd_count.device
        return {
            "cap_loss": torch.zeros((), device=dev),
            "alpha_floor_loss": torch.zeros((), device=dev),
        }

    def _to_stack(self, feats: Union[List[torch.Tensor], torch.Tensor]) -> torch.Tensor:
        if isinstance(feats, list):
            assert len(feats) > 0
            return torch.stack(feats, dim=1)
        assert feats.dim() == 4, f"Expect [B,L,N,C], got {feats.shape}"
        return feats

    def _cross_calibrate(self, rgb_feat: torch.Tensor, tir_feat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if not self.use_cross_calib:
            return rgb_feat, tir_feat

        if self.calib_token_wise:
            tir_ctx = tir_feat
            rgb_ctx = rgb_feat
        else:
            tir_ctx = tir_feat.mean(dim=1, keepdim=True)
            rgb_ctx = rgb_feat.mean(dim=1, keepdim=True)

        gate_r = torch.sigmoid(self.rgb_from_tir(tir_ctx))
        gate_t = torch.sigmoid(self.tir_from_rgb(rgb_ctx))
        gamma = torch.tanh(self.calib_gamma)
        rgb_out = rgb_feat + gamma * gate_r * rgb_feat
        tir_out = tir_feat + gamma * gate_t * tir_feat
        return rgb_out, tir_out

    def _residual_mixer_aggregate(self, rgb_layers: torch.Tensor, tir_layers: torch.Tensor):
        layer_desc = 0.5 * (rgb_layers.mean(dim=2) + tir_layers.mean(dim=2))  # [B,L,C]
        gain_logits = self.shared_layer_mixer(layer_desc).squeeze(-1)          # [B,L]
        layer_gain = 1.0 + 0.5 * torch.tanh(gain_logits)                       # [B,L] in (0.5, 1.5)

        rgb_fused = torch.mean(rgb_layers * layer_gain[:, :, None, None], dim=1)
        tir_fused = torch.mean(tir_layers * layer_gain[:, :, None, None], dim=1)
        return rgb_fused, tir_fused, layer_gain

    def forward(
        self,
        rgb_feats: Union[List[torch.Tensor], torch.Tensor],
        tir_feats: Union[List[torch.Tensor], torch.Tensor],
        layer_ids_in: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        rgb_stack = self._to_stack(rgb_feats)
        tir_stack = self._to_stack(tir_feats)

        assert rgb_stack.shape == tir_stack.shape
        B, L, N, C = rgb_stack.shape
        assert C == self.dim, f"Expect dim={self.dim}, got {C}"
        assert L <= self.max_layers, f"L={L} > max_layers={self.max_layers}"

        rgb_base = self.base_norm(rgb_stack[:, -1])
        tir_base = self.base_norm(tir_stack[:, -1])

        if layer_ids_in is None:
            layer_ids = torch.arange(L, device=rgb_stack.device, dtype=torch.long)
        else:
            layer_ids = torch.as_tensor(layer_ids_in, device=rgb_stack.device, dtype=torch.long)
            assert layer_ids.numel() == L, f"layer_ids num={layer_ids.numel()} != L={L}"
            assert int(layer_ids.max().item()) < self.max_layers

        with torch.no_grad():
            self._fwd_count += 1
            fwd_idx = int(self._fwd_count.item())

        X = torch.stack([rgb_stack, tir_stack], dim=2)
        X = X + self.layer_emb[layer_ids].view(1, L, 1, 1, C) + self.mod_emb.view(1, 1, 2, 1, C)
        Xn = self.norm1(X)

        X2d = Xn.permute(0, 3, 4, 1, 2).contiguous().view(B * N, C, L, 2)
        Y2d = self.mamba2d(X2d)
        Y = Y2d.view(B, N, C, L, 2).permute(0, 3, 4, 1, 2).contiguous()

        Yn = self.norm2(X + Y)
        rgb_layers = Yn[:, :, 0]
        tir_layers = Yn[:, :, 1]

        if self.agg == "sum":
            fused_rgb = rgb_layers.sum(dim=1)
            fused_tir = tir_layers.sum(dim=1)
            layer_gain = None
        elif self.agg == "mean":
            fused_rgb = rgb_layers.mean(dim=1)
            fused_tir = tir_layers.mean(dim=1)
            layer_gain = None
        else:
            fused_rgb, fused_tir, layer_gain = self._residual_mixer_aggregate(rgb_layers, tir_layers)

        fused_rgb = self.out_norm(fused_rgb)
        fused_tir = self.out_norm(fused_tir)

        beta = torch.sigmoid(self.beta)
        delta_rgb = self.delta_norm(fused_rgb - rgb_base)
        delta_tir = self.delta_norm(fused_tir - tir_base)

        if self.output_mode == "feature":
            rgb_out = rgb_base + beta * delta_rgb
            tir_out = tir_base + beta * delta_tir
        else:
            rgb_out = beta * delta_rgb
            tir_out = beta * delta_tir

        rgb_out, tir_out = self._cross_calibrate(rgb_out, tir_out)

        self._aux_losses = {
            "cap_loss": rgb_out.new_zeros(()),
            "alpha_floor_loss": rgb_out.new_zeros(()),
        }

        if self.training and self._should_print(fwd_idx):
            gamma_val = float(torch.tanh(self.calib_gamma)) if self.calib_gamma is not None else 0.0
            msg = (
                f"[LayerModMamba2D-ResidualMixer][FWD={fwd_idx}] "
                f"L={L} N={N} beta={float(beta):.4f} gamma={gamma_val:.4f} "
                f"rgb(delta_std,norm)=({float(delta_rgb.std()):.2e},{float(delta_rgb.norm(dim=-1).mean()):.2f}) "
                f"tir(delta_std,norm)=({float(delta_tir.std()):.2e},{float(delta_tir.norm(dim=-1).mean()):.2f})"
            )
            if layer_gain is not None:
                msg += f" layer_gain={torch.mean(layer_gain, dim=0).detach().cpu().tolist()}"
            _rank0_print(msg)

        return rgb_out, tir_out
