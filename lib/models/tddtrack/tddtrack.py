"""TDDTrack: Temporal Dual-Memory Disambiguation for RGB-T Tracking."""

import math
import os
from typing import Optional

import torch
from torch import nn
from torch.nn.modules.transformer import _get_clones
import torch.nn.functional as F

from lib.models.layers.head import build_box_head, conv
from lib.models.tddtrack.vit_care import vit_base_patch16_224
from lib.utils.box_ops import box_xyxy_to_cxcywh


class DualMemoryModule(nn.Module):
    """Sequence-local positive/counter-evidence memory module.

    Positive memory is fused into the current search feature map.
    Negative memory acts as counter-evidence and refines features before the prediction head.
    A lightweight residual score bias is retained only as ambiguity-aware disambiguation.
    """

    def __init__(self, dim: int, cfg=None, input_dim: Optional[int] = None):
        super().__init__()
        self.dim = dim
        self.input_dim = input_dim if input_dim is not None else dim

        drm_cfg = getattr(getattr(cfg, 'MODEL', None), 'DRM', None) if cfg is not None else None
        self.topk = int(getattr(drm_cfg, 'TOPK', 5)) if drm_cfg is not None else 5
        self.neg_bank_size = int(getattr(drm_cfg, 'BANK_SIZE', 8)) if drm_cfg is not None else 8
        self.neg_score_ratio = float(getattr(drm_cfg, 'NEG_SCORE_RATIO', 0.65)) if drm_cfg is not None else 0.65
        self.neg_sim_thresh = float(getattr(drm_cfg, 'NEG_SIM_THRESH', 0.45)) if drm_cfg is not None else 0.45
        self.neg_dist_thresh = float(getattr(drm_cfg, 'NEG_DIST_THRESH', 2.5)) if drm_cfg is not None else 2.5
        self.pos_update_momentum = float(getattr(drm_cfg, 'POS_MOMENTUM', 0.85)) if drm_cfg is not None else 0.85
        self.neg_update_momentum = float(getattr(drm_cfg, 'NEG_MOMENTUM', 0.85)) if drm_cfg is not None else 0.85
        self.response_bias_weight = float(getattr(drm_cfg, 'BIAS_WEIGHT', 0.08)) if drm_cfg is not None else 0.08
        self.feature_suppress_weight = float(getattr(drm_cfg, 'FEATURE_SUPPRESS_WEIGHT', 0.25)) if drm_cfg is not None else 0.25
        self.risk_threshold = float(getattr(drm_cfg, 'RISK_THRESHOLD', 0.55)) if drm_cfg is not None else 0.55
        self.contrast_margin = float(getattr(drm_cfg, 'MARGIN', 0.20)) if drm_cfg is not None else 0.20
        self.pos_conf_thresh = float(getattr(drm_cfg, 'POS_CONF_THRESH', 0.35)) if drm_cfg is not None else 0.35
        self.pos_consistency_thresh = float(getattr(drm_cfg, 'POS_CONSIST_THRESH', 0.35)) if drm_cfg is not None else 0.35
        self.pos_merge_alpha = float(getattr(drm_cfg, 'POS_MERGE_ALPHA', 0.65)) if drm_cfg is not None else 0.65
        self.neg_merge_sim_thresh = float(getattr(drm_cfg, 'NEG_MERGE_SIM_THRESH', 0.90)) if drm_cfg is not None else 0.90
        self.neg_age_max = int(getattr(drm_cfg, 'NEG_MAX_AGE', 30)) if drm_cfg is not None else 30
        self.neg_topk_agg = int(getattr(drm_cfg, 'NEG_TOPK_AGG', 3)) if drm_cfg is not None else 3
        self.neg_gate_scale = float(getattr(drm_cfg, 'NEG_GATE_SCALE', 8.0)) if drm_cfg is not None else 8.0

        self.pos_proj = nn.Linear(self.input_dim, dim)
        self.pos_value = nn.Linear(dim, dim)
        self.pos_out = nn.Conv2d(dim, dim, kernel_size=1)
        self.pos_norm = nn.LayerNorm(dim)

    def project_positive_memory(self, template_tokens: torch.Tensor) -> torch.Tensor:
        pos_memory = template_tokens.mean(dim=1)
        pos_memory = self.pos_norm(self.pos_proj(pos_memory))
        return F.normalize(pos_memory, dim=-1)

    def merge_positive_memory(self, template_pos: torch.Tensor, online_pos: Optional[torch.Tensor]) -> torch.Tensor:
        if online_pos is None:
            return F.normalize(template_pos, dim=-1)
        if online_pos.dim() == 1:
            online_pos = online_pos.unsqueeze(0).expand_as(template_pos)
        merged = self.pos_merge_alpha * template_pos + (1.0 - self.pos_merge_alpha) * online_pos.to(template_pos.device)
        return F.normalize(merged, dim=-1)

    def fuse_positive_memory(self, feat_map: torch.Tensor, pos_memory: torch.Tensor):
        q = F.normalize(feat_map, dim=1)
        k = F.normalize(pos_memory, dim=-1).unsqueeze(-1).unsqueeze(-1)
        attn = torch.sigmoid((q * k).sum(dim=1, keepdim=True))
        value = self.pos_value(pos_memory).unsqueeze(-1).unsqueeze(-1)
        fused = feat_map + self.pos_out(attn * value)
        return fused, attn

    @staticmethod
    def _flatten_score_map(score_map: torch.Tensor) -> torch.Tensor:
        if score_map.dim() == 4:
            return score_map[:, 0]
        if score_map.dim() == 3:
            return score_map
        raise ValueError(f"Unsupported score_map shape: {score_map.shape}")

    def extract_peak_features(self, score_map: torch.Tensor, feat_map: torch.Tensor, topk: Optional[int] = None):
        topk = topk or self.topk
        score = self._flatten_score_map(score_map)
        B, H, W = score.shape
        flat = score.view(B, -1)
        k = min(topk, flat.size(-1))
        vals, inds = torch.topk(flat, k=k, dim=-1)
        ys = inds // W
        xs = inds % W

        feat_flat = feat_map.flatten(2).permute(0, 2, 1).contiguous()
        gather_index = inds.unsqueeze(-1).expand(-1, -1, feat_flat.size(-1))
        feats = torch.gather(feat_flat, 1, gather_index)
        return {
            'scores': vals,
            'indices': inds,
            'xs': xs,
            'ys': ys,
            'features': feats,
            'height': H,
            'width': W,
        }

    @staticmethod
    def _ensure_neg_item(mem):
        if isinstance(mem, dict):
            item = dict(mem)
            item['feat'] = F.normalize(item['feat'].detach(), dim=0)
            if 'age' not in item:
                item['age'] = 0
            return item
        return {'feat': F.normalize(mem.detach(), dim=0), 'age': 0}

    def age_negative_memory(self, neg_bank):
        if neg_bank is None:
            return []
        aged = []
        for item in neg_bank:
            item = self._ensure_neg_item(item)
            item['age'] = int(item.get('age', 0)) + 1
            if item['age'] <= self.neg_age_max:
                aged.append(item)
        return aged

    def update_positive_memory(self, pos_memory: Optional[torch.Tensor], main_feat: torch.Tensor, main_score: torch.Tensor,
                               template_pos_memory: Optional[torch.Tensor] = None):
        main_feat = F.normalize(main_feat.detach(), dim=0)
        if pos_memory is None:
            seed = template_pos_memory.detach() if template_pos_memory is not None else main_feat
            return F.normalize(seed, dim=0)

        if float(main_score.detach().item()) < self.pos_conf_thresh:
            return pos_memory.detach()

        ref = pos_memory.detach()
        sim_cur = F.cosine_similarity(main_feat.unsqueeze(0), F.normalize(ref, dim=0).unsqueeze(0), dim=-1).item()
        if template_pos_memory is not None:
            sim_tmp = F.cosine_similarity(
                main_feat.unsqueeze(0),
                F.normalize(template_pos_memory.detach(), dim=0).unsqueeze(0),
                dim=-1
            ).item()
            sim_cur = max(sim_cur, sim_tmp)
        if sim_cur < self.pos_consistency_thresh:
            return pos_memory.detach()

        updated = self.pos_update_momentum * pos_memory.detach() + (1.0 - self.pos_update_momentum) * main_feat
        return F.normalize(updated, dim=0)

    def select_negative_events(self, peak_dict, sample_index: int, pos_memory: Optional[torch.Tensor] = None):
        scores = peak_dict['scores'][sample_index]
        xs = peak_dict['xs'][sample_index].float()
        ys = peak_dict['ys'][sample_index].float()
        feats = peak_dict['features'][sample_index]

        if scores.numel() <= 1:
            return []

        main_feat = F.normalize(feats[0], dim=0)
        main_score = scores[0]
        pos_ref = F.normalize(pos_memory, dim=0) if pos_memory is not None else None
        candidates = []
        for idx in range(1, scores.numel()):
            score_i = scores[idx]
            if score_i < self.neg_score_ratio * main_score:
                continue
            dist = torch.sqrt((xs[idx] - xs[0]) ** 2 + (ys[idx] - ys[0]) ** 2)
            if dist < self.neg_dist_thresh:
                continue
            feat_i = F.normalize(feats[idx], dim=0)
            sim_main = F.cosine_similarity(main_feat.unsqueeze(0), feat_i.unsqueeze(0), dim=-1).squeeze(0)
            if pos_ref is not None:
                sim_pos = F.cosine_similarity(pos_ref.unsqueeze(0), feat_i.unsqueeze(0), dim=-1).squeeze(0)
                sim = torch.maximum(sim_main, sim_pos)
            else:
                sim = sim_main
            if sim < self.neg_sim_thresh:
                continue
            candidates.append({
                'feat': feat_i.detach(),
                'score': score_i.detach(),
                'distance': dist.detach(),
                'similarity': sim.detach(),
                'coord': torch.stack([xs[idx], ys[idx]]).detach(),
                'age': 0
            })
        return candidates

    def update_negative_memory(self, neg_bank, neg_events):
        if neg_bank is None:
            neg_bank = []
        updated_bank = [self._ensure_neg_item(item) for item in neg_bank]
        updated_bank = self.age_negative_memory(updated_bank)

        for event in neg_events or []:
            feat = F.normalize(event['feat'].detach(), dim=0)
            new_item = {
                'feat': feat,
                'score': event.get('score', None),
                'distance': event.get('distance', None),
                'similarity': event.get('similarity', None),
                'coord': event.get('coord', None),
                'age': 0
            }
            if len(updated_bank) == 0:
                updated_bank.append(new_item)
                continue
            sims = [
                F.cosine_similarity(feat.unsqueeze(0), self._ensure_neg_item(mem)['feat'].unsqueeze(0), dim=-1).item()
                for mem in updated_bank
            ]
            max_sim = max(sims)
            max_idx = sims.index(max_sim)
            if max_sim > self.neg_merge_sim_thresh:
                ref = self._ensure_neg_item(updated_bank[max_idx])
                merged_feat = self.neg_update_momentum * ref['feat'] + (1.0 - self.neg_update_momentum) * feat
                ref['feat'] = F.normalize(merged_feat, dim=0)
                ref['score'] = new_item['score'] if new_item['score'] is not None else ref.get('score', None)
                ref['distance'] = new_item['distance'] if new_item['distance'] is not None else ref.get('distance', None)
                ref['similarity'] = new_item['similarity'] if new_item['similarity'] is not None else ref.get('similarity', None)
                ref['coord'] = new_item['coord'] if new_item['coord'] is not None else ref.get('coord', None)
                ref['age'] = 0
                updated_bank[max_idx] = ref
            else:
                updated_bank.append(new_item)
            if len(updated_bank) > self.neg_bank_size:
                updated_bank = sorted(updated_bank, key=lambda x: x.get('age', 0))[:self.neg_bank_size]
        return updated_bank

    def _neg_bank_to_feats(self, neg_bank, device):
        feats = []
        weights = []
        for item in neg_bank or []:
            entry = self._ensure_neg_item(item)
            feats.append(entry['feat'].to(device))
            age = float(entry.get('age', 0))
            weights.append(math.exp(-age / max(float(self.neg_age_max), 1.0)))
        if len(feats) == 0:
            return None, None
        feats = torch.stack([F.normalize(f, dim=0) for f in feats], dim=0)
        weights = torch.tensor(weights, device=device, dtype=feats.dtype)
        return feats, weights

    def contrastive_drm_loss(self, anchor_feat: torch.Tensor, pos_memory: Optional[torch.Tensor], neg_bank):
        if pos_memory is None or neg_bank is None or len(neg_bank) == 0:
            return anchor_feat.new_tensor(0.0)
        anchor = F.normalize(anchor_feat, dim=0)
        pos = F.normalize(pos_memory, dim=0)
        neg_feats, _ = self._neg_bank_to_feats(neg_bank, anchor_feat.device)
        if neg_feats is None:
            return anchor_feat.new_tensor(0.0)
        pos_dist = 1.0 - F.cosine_similarity(anchor.unsqueeze(0), pos.unsqueeze(0), dim=-1)
        neg_dist = 1.0 - F.cosine_similarity(anchor.unsqueeze(0), neg_feats, dim=-1)
        hardest_neg = neg_dist.min()
        return F.relu(pos_dist - hardest_neg + self.contrast_margin)

    def compute_counter_evidence_map(self, feat_map: torch.Tensor, neg_bank):
        if neg_bank is None or len(neg_bank) == 0:
            zeros = feat_map.new_zeros(feat_map.size(0), 1, feat_map.size(2), feat_map.size(3))
            return zeros, zeros
        feat = F.normalize(feat_map, dim=1)
        neg_feats, neg_weights = self._neg_bank_to_feats(neg_bank, feat_map.device)
        if neg_feats is None:
            zeros = feat_map.new_zeros(feat_map.size(0), 1, feat_map.size(2), feat_map.size(3))
            return zeros, zeros
        sim = torch.einsum('bchw,mc->bmhw', feat, neg_feats)
        weight_map = neg_weights.view(1, -1, 1, 1)
        weighted = sim * weight_map
        k = min(self.neg_topk_agg, weighted.size(1))
        topk = torch.topk(weighted, k=k, dim=1).values
        risk = topk.mean(dim=1, keepdim=True)
        return risk, sim.max(dim=1, keepdim=True)[0]

    def ambiguity_gate(self, score_map: torch.Tensor) -> torch.Tensor:
        score = self._flatten_score_map(score_map)
        flat = score.view(score.size(0), -1)
        if flat.size(-1) < 2:
            return flat.new_zeros(flat.size(0), 1, 1, 1)
        top2 = torch.topk(flat, k=2, dim=-1).values
        ratio = top2[:, 1] / (top2[:, 0] + 1e-6)
        gate = torch.clamp((ratio - self.neg_score_ratio) / (1.0 - self.neg_score_ratio + 1e-6), 0.0, 1.0)
        return gate.view(-1, 1, 1, 1)

    def refine_with_negative_memory(self, feat_map: torch.Tensor, score_map: torch.Tensor, neg_bank):
        if neg_bank is None or len(neg_bank) == 0:
            return feat_map, {
                'drm_gate': None,
                'drm_risk_map': None,
                'drm_counter_map': None,
                'drm_feature_suppress': None
            }
        risk_map, counter_map = self.compute_counter_evidence_map(feat_map, neg_bank)
        gate = self.ambiguity_gate(score_map)
        suppress = gate * torch.sigmoid(self.neg_gate_scale * (risk_map - self.risk_threshold))
        refined = feat_map * (1.0 - self.feature_suppress_weight * suppress)
        return refined, {
            'drm_gate': gate,
            'drm_risk_map': risk_map,
            'drm_counter_map': counter_map,
            'drm_feature_suppress': suppress
        }

    def apply_negative_bias(self, score_map: torch.Tensor, feat_map: torch.Tensor, neg_bank):
        if neg_bank is None or len(neg_bank) == 0:
            return score_map, {'drm_gate': None, 'drm_risk_map': None}
        risk_map, _ = self.compute_counter_evidence_map(feat_map, neg_bank)
        risk_map = torch.relu(risk_map - self.risk_threshold)
        gate = self.ambiguity_gate(score_map)
        adjusted = score_map - gate * self.response_bias_weight * risk_map
        return adjusted, {'drm_gate': gate, 'drm_risk_map': risk_map}


class ModalityInterferencePrior(nn.Module):
    """Raw interference prior + lightweight temporal reliability state.

    Design:
      1) raw interference prior remains the main driver for fusion gate;
      2) temporal branch only estimates modality reliability, and does NOT rewrite the raw prior;
      3) neg_strength is normalized before being sent to gate stats.
    """

    def __init__(
        self,
        dim: int,
        feat_sz: int,
        topk: int = 5,
        neg_ratio: float = 0.65,
        quality_momentum: float = 0.85,
        trend_momentum: float = 0.80,
        bad_quality_thresh: float = 0.42,
    ):
        super().__init__()
        self.dim = dim
        self.feat_sz = feat_sz
        self.topk = topk
        self.neg_ratio = neg_ratio
        self.quality_momentum = quality_momentum
        self.trend_momentum = trend_momentum
        self.bad_quality_thresh = bad_quality_thresh

        self.decode = conv(dim, dim)
        self.score_head = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim, 1, kernel_size=1),
        )

    @staticmethod
    def _flatten_score_map(score_map: torch.Tensor) -> torch.Tensor:
        if score_map.dim() == 4:
            return score_map[:, 0]
        if score_map.dim() == 3:
            return score_map
        raise ValueError(f"Unsupported score_map shape: {score_map.shape}")

    def tokens_to_map(self, feat_tokens: torch.Tensor):
        B, HW, C = feat_tokens.shape
        feat = feat_tokens.transpose(1, 2).contiguous().view(B, C, self.feat_sz, self.feat_sz)
        feat = self.decode(feat)
        return feat

    def build_score_map(self, feat_map: torch.Tensor, template_summary: Optional[torch.Tensor] = None):
        score_map = self.score_head(feat_map)
        if template_summary is not None:
            feat_n = F.normalize(feat_map, dim=1)
            temp_n = F.normalize(template_summary, dim=-1).unsqueeze(-1).unsqueeze(-1)
            sim_map = (feat_n * temp_n).sum(dim=1, keepdim=True)
            score_map = score_map + sim_map
        return score_map

    def _normalize_neg_strength(self, neg_strength: torch.Tensor, main_peak: torch.Tensor) -> torch.Tensor:
        main_scale = main_peak.abs() + 1e-6
        neg_strength_norm = torch.log1p(neg_strength / main_scale)
        return torch.clamp(neg_strength_norm, 0.0, 2.5)

    def _compute_frame_quality(
        self,
        main_peak: torch.Tensor,
        second_peak: torch.Tensor,
        ambiguity: torch.Tensor,
        neg_count: torch.Tensor,
        neg_strength_norm: torch.Tensor,
        risk_mean: torch.Tensor,
        risk_max: torch.Tensor,
    ):
        main_scale = main_peak.abs() + 1e-6
        peak_margin = torch.clamp((main_peak - second_peak) / main_scale, 0.0, 1.0)
        ambiguity_good = torch.clamp(1.0 - ambiguity, 0.0, 1.0)
        neg_count_den = max(float(self.topk - 1), 1.0)
        neg_count_good = 1.0 - torch.clamp(neg_count / neg_count_den, 0.0, 1.0)
        neg_strength_good = 1.0 - torch.clamp(neg_strength_norm / 2.5, 0.0, 1.0)
        risk_mean_good = 1.0 - torch.clamp(risk_mean, 0.0, 1.0)
        risk_max_good = 1.0 - torch.clamp(risk_max, 0.0, 1.0)

        quality = (
            0.24 * peak_margin +
            0.20 * ambiguity_good +
            0.16 * neg_count_good +
            0.16 * neg_strength_good +
            0.14 * risk_mean_good +
            0.10 * risk_max_good
        )
        return torch.clamp(quality, 0.0, 1.0)

    def _valid_temporal_state(self, temporal_state, ref_tensor: torch.Tensor) -> bool:
        if temporal_state is None or not isinstance(temporal_state, dict):
            return False
        required_keys = ['q_prev', 'q_ema', 'trend_ema', 'bad_count']
        for key in required_keys:
            if key not in temporal_state:
                return False
            if temporal_state[key].shape != ref_tensor.shape:
                return False
        return True

    def _init_temporal_state(self, quality_frame: torch.Tensor):
        q_detach = quality_frame.detach()
        return {
            'q_prev': q_detach,
            'q_ema': q_detach,
            'trend_ema': torch.zeros_like(q_detach),
            'bad_count': (q_detach < self.bad_quality_thresh).float(),
        }

    def _update_temporal_state(self, quality_frame: torch.Tensor, temporal_state=None):
        if not self._valid_temporal_state(temporal_state, quality_frame):
            temporal_state = self._init_temporal_state(quality_frame)

        q_detach = quality_frame.detach()
        prev_q = temporal_state['q_prev']
        prev_q_ema = temporal_state['q_ema']
        prev_trend = temporal_state['trend_ema']
        prev_bad_count = temporal_state['bad_count']

        q_ema = self.quality_momentum * prev_q_ema + (1.0 - self.quality_momentum) * q_detach
        delta_q = q_detach - prev_q
        trend_ema = self.trend_momentum * prev_trend + (1.0 - self.trend_momentum) * delta_q
        bad_mask = (q_detach < self.bad_quality_thresh).float()
        bad_count = bad_mask * (prev_bad_count + 1.0)

        bad_penalty = torch.tanh(bad_count / 4.0)
        temporal_quality = 0.72 * quality_frame + 0.22 * q_ema + 0.04 * trend_ema - 0.02 * bad_penalty
        temporal_quality = torch.clamp(temporal_quality, 0.0, 1.0)

        new_state = {
            'q_prev': q_detach,
            'q_ema': q_ema.detach(),
            'trend_ema': trend_ema.detach(),
            'bad_count': bad_count.detach(),
        }
        return {
            'quality_frame': quality_frame,
            'quality_ema': q_ema,
            'quality_trend': trend_ema,
            'bad_count': bad_count,
            'temporal_quality': temporal_quality,
            'temporal_state': new_state,
        }

    def extract_stats(
        self,
        feat_tokens: torch.Tensor,
        template_tokens: Optional[torch.Tensor] = None,
        temporal_state=None,
    ):
        feat_map = self.tokens_to_map(feat_tokens)

        template_summary = None
        if template_tokens is not None:
            template_summary = template_tokens.mean(dim=1)

        score_map = self.build_score_map(feat_map, template_summary=template_summary)
        flat = self._flatten_score_map(score_map).view(score_map.size(0), -1)

        topk = min(self.topk, flat.size(-1))
        vals, _ = torch.topk(flat, k=topk, dim=-1)
        main_peak = vals[:, 0]
        second_peak = vals[:, 1] if topk > 1 else vals[:, 0]

        ambiguity = second_peak / (main_peak + 1e-6)

        if topk > 1:
            secondary = vals[:, 1:]
            neg_count = (secondary > (self.neg_ratio * main_peak.unsqueeze(-1))).float().sum(dim=-1)
            neg_strength = secondary.mean(dim=-1)
        else:
            neg_count = torch.zeros_like(main_peak)
            neg_strength = torch.zeros_like(main_peak)

        neg_strength_norm = self._normalize_neg_strength(neg_strength, main_peak)

        risk_map = torch.sigmoid(score_map)
        risk_mean = risk_map.mean(dim=(1, 2, 3))
        risk_max = risk_map.amax(dim=(1, 2, 3))

        quality_frame = self._compute_frame_quality(
            main_peak=main_peak,
            second_peak=second_peak,
            ambiguity=ambiguity,
            neg_count=neg_count,
            neg_strength_norm=neg_strength_norm,
            risk_mean=risk_mean,
            risk_max=risk_max,
        )

        temporal_stats = self._update_temporal_state(quality_frame, temporal_state=temporal_state)

        return {
            'feat_map': feat_map,
            'score_map': score_map,
            'main_peak': main_peak,
            'second_peak': second_peak,
            'ambiguity': ambiguity,
            'neg_count': neg_count,
            'neg_strength': neg_strength,
            'neg_strength_norm': neg_strength_norm,
            'risk_mean': risk_mean,
            'risk_max': risk_max,
            **temporal_stats,
        }


class TargetAwareSharedDiffResidual(nn.Module):
    """Shared-difference residual fusion with interference-aware gates.

    v4 design:
      - raw interference prior is still the main prior;
      - temporal_quality only acts as an auxiliary reliability signal;
      - temporal_quality is injected both into gate statistics and into a *mild* post-scale on alpha/beta.
    """

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.norm_r = nn.LayerNorm(dim)
        self.norm_t = nn.LayerNorm(dim)

        self.shared_mlp = nn.Sequential(
            nn.LayerNorm(dim * 7),
            nn.Linear(dim * 7, dim * 2),
            nn.GELU(),
            nn.Linear(dim * 2, dim * 2),
        )
        self.diff_mlp = nn.Sequential(
            nn.LayerNorm(dim * 4),
            nn.Linear(dim * 4, dim * 2),
            nn.GELU(),
            nn.Linear(dim * 2, dim * 2),
        )

        self.search_shared_scale = nn.Parameter(torch.tensor(0.12))
        self.template_shared_scale = nn.Parameter(torch.tensor(0.03))
        self.search_diff_scale = nn.Parameter(torch.tensor(0.18))

        # 11 base stats + 10 raw prior stats + 2 temporal quality stats
        self.stats_dim = 23

        self.shared_gate_mlp = nn.Sequential(
            nn.LayerNorm(self.stats_dim),
            nn.Linear(self.stats_dim, dim // 2),
            nn.GELU(),
            nn.Linear(dim // 2, 2),
        )
        self.diff_gate_mlp = nn.Sequential(
            nn.LayerNorm(self.stats_dim),
            nn.Linear(self.stats_dim, dim // 2),
            nn.GELU(),
            nn.Linear(dim // 2, 2),
        )

        self.alpha_base = 0.02
        self.alpha_span = 0.18
        self.beta_base = 0.00
        self.beta_span = 0.28

        self.debug = False
        self.debug_interval = 50
        self._debug_step = 0

        nn.init.zeros_(self.shared_mlp[-1].bias)
        nn.init.zeros_(self.diff_mlp[-1].bias)
        nn.init.trunc_normal_(self.shared_gate_mlp[-1].weight, std=0.02)
        nn.init.constant_(self.shared_gate_mlp[-1].bias, 0.0)
        nn.init.trunc_normal_(self.diff_gate_mlp[-1].weight, std=0.02)
        nn.init.constant_(self.diff_gate_mlp[-1].bias, 0.0)

    @staticmethod
    def _norm(x: torch.Tensor) -> torch.Tensor:
        return F.normalize(x, dim=-1)

    def _target_weights(self, search_feat: torch.Tensor, template_summary: torch.Tensor, temperature: float = 12.0) -> torch.Tensor:
        sim = torch.einsum('bnc,bc->bn', self._norm(search_feat), self._norm(template_summary))
        return F.softmax(sim * temperature, dim=1)

    @staticmethod
    def _soft_peakness(w: torch.Tensor) -> torch.Tensor:
        return w.max(dim=1)[0]

    @staticmethod
    def _soft_entropy(w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        return -(w * torch.log(w + eps)).sum(dim=1)

    def _build_gate_stats(self, wr, wt, sr_summary, st_summary, template_common, common_sum, prior_stats=None):
        peak_r = self._soft_peakness(wr)
        peak_t = self._soft_peakness(wt)

        entropy_r = self._soft_entropy(wr)
        entropy_t = self._soft_entropy(wt)

        pos_r = F.cosine_similarity(self._norm(sr_summary), self._norm(template_common), dim=-1)
        pos_t = F.cosine_similarity(self._norm(st_summary), self._norm(template_common), dim=-1)

        diff_energy = (sr_summary - st_summary).pow(2).mean(dim=-1)
        gap_energy = (template_common - common_sum).pow(2).mean(dim=-1)

        mean_wr = wr.mean(dim=1)
        mean_wt = wt.mean(dim=1)
        peak_ratio_r = peak_r / (mean_wr + 1e-6)
        peak_ratio_t = peak_t / (mean_wt + 1e-6)

        sim_gap = (pos_r - pos_t).abs()

        stats_list = [
            pos_r,
            pos_t,
            peak_r,
            peak_t,
            entropy_r,
            entropy_t,
            diff_energy,
            gap_energy,
            peak_ratio_r,
            peak_ratio_t,
            sim_gap,
        ]

        if prior_stats is not None:
            stats_list.extend([
                prior_stats['ambiguity_r'],
                prior_stats['ambiguity_t'],
                prior_stats['neg_count_r'],
                prior_stats['neg_count_t'],
                prior_stats['neg_strength_r'],
                prior_stats['neg_strength_t'],
                prior_stats['risk_mean_r'],
                prior_stats['risk_mean_t'],
                prior_stats['risk_max_r'],
                prior_stats['risk_max_t'],
                prior_stats.get('temporal_quality_r', torch.zeros_like(pos_r)),
                prior_stats.get('temporal_quality_t', torch.zeros_like(pos_t)),
            ])
        else:
            zeros = torch.zeros_like(pos_r)
            stats_list.extend([zeros] * 12)

        return torch.stack(stats_list, dim=-1)

    def _compute_dynamic_injection_gates(self, stats: torch.Tensor, temporal_quality_r=None, temporal_quality_t=None):
        shared_logits = self.shared_gate_mlp(stats)
        diff_logits = self.diff_gate_mlp(stats)

        shared_w = torch.softmax(shared_logits, dim=-1)
        diff_w = torch.softmax(diff_logits, dim=-1)

        alpha_r = self.alpha_base + self.alpha_span * shared_w[:, 0]
        alpha_t = self.alpha_base + self.alpha_span * shared_w[:, 1]
        beta_r = self.beta_base + self.beta_span * diff_w[:, 0]
        beta_t = self.beta_base + self.beta_span * diff_w[:, 1]

        if temporal_quality_r is not None and temporal_quality_t is not None:
            # Mild reliability post-scale: keep raw prior as the main signal,
            # let temporal quality only fine-adjust the final injection amplitude.
            alpha_scale_r = 0.94 + 0.12 * temporal_quality_r
            alpha_scale_t = 0.94 + 0.12 * temporal_quality_t
            beta_scale_r = 0.90 + 0.16 * temporal_quality_r
            beta_scale_t = 0.90 + 0.16 * temporal_quality_t
            alpha_r = alpha_r * alpha_scale_r
            alpha_t = alpha_t * alpha_scale_t
            beta_r = beta_r * beta_scale_r
            beta_t = beta_t * beta_scale_t

        alpha_r = alpha_r.view(-1, 1, 1)
        alpha_t = alpha_t.view(-1, 1, 1)
        beta_r = beta_r.view(-1, 1, 1)
        beta_t = beta_t.view(-1, 1, 1)
        return alpha_r, alpha_t, beta_r, beta_t, shared_w, diff_w

    def forward(self, search_feat_r, search_feat_t, template_feat_r, template_feat_t, prior_stats=None):
        sr = self.norm_r(search_feat_r)
        st = self.norm_t(search_feat_t)
        tr = self.norm_r(template_feat_r)
        tt = self.norm_t(template_feat_t)

        tr_summary = tr.mean(dim=1)
        tt_summary = tt.mean(dim=1)

        wr = self._target_weights(sr, tr_summary)
        wt = self._target_weights(st, tt_summary)

        sr_summary = torch.sum(sr * wr.unsqueeze(-1), dim=1)
        st_summary = torch.sum(st * wt.unsqueeze(-1), dim=1)

        common_sum = 0.5 * (sr_summary + st_summary)
        common_mul = sr_summary * st_summary
        template_common = 0.5 * (tr_summary + tt_summary)
        cross_gap = (template_common - common_sum).abs()

        shared_in = torch.cat([
            tr_summary, tt_summary, sr_summary, st_summary,
            common_sum, common_mul, cross_gap
        ], dim=-1)
        shared_pair = self.shared_mlp(shared_in).unsqueeze(1)
        shared_r, shared_t = torch.chunk(shared_pair, 2, dim=-1)

        target_conf = 0.5 * (wr + wt)
        diff_raw = sr - st
        diff_abs = diff_raw.abs()
        diff_sum = sr + st
        diff_mul = sr * st
        diff_in = torch.cat([diff_raw, diff_abs, diff_sum, diff_mul], dim=-1)
        diff_pair = self.diff_mlp(diff_in)
        diff_r, diff_t = torch.chunk(diff_pair, 2, dim=-1)

        diff_r = diff_r * target_conf.unsqueeze(-1)
        diff_t = diff_t * target_conf.unsqueeze(-1)

        gate_stats = self._build_gate_stats(
            wr=wr,
            wt=wt,
            sr_summary=sr_summary,
            st_summary=st_summary,
            template_common=template_common,
            common_sum=common_sum,
            prior_stats=prior_stats,
        )

        tq_r = prior_stats.get('temporal_quality_r', None) if prior_stats is not None else None
        tq_t = prior_stats.get('temporal_quality_t', None) if prior_stats is not None else None
        alpha_r, alpha_t, beta_r, beta_t, shared_w, diff_w = self._compute_dynamic_injection_gates(
            gate_stats, temporal_quality_r=tq_r, temporal_quality_t=tq_t
        )

        search_feat_r = search_feat_r + alpha_r * shared_r
        search_feat_t = search_feat_t + alpha_t * shared_t
        search_feat_r = search_feat_r + beta_r * diff_r
        search_feat_t = search_feat_t + beta_t * diff_t

        template_feat_r = template_feat_r + self.template_shared_scale * shared_r
        template_feat_t = template_feat_t + self.template_shared_scale * shared_t

        self._debug_step += 1
        if self.debug and (self._debug_step % self.debug_interval == 0):
            with torch.no_grad():
                print("\n[TargetAwareSharedDiffResidual]")
                print("  step:", self._debug_step)
                print("  alpha_r mean/min/max: {:.4f} / {:.4f} / {:.4f}".format(
                    alpha_r.mean().item(), alpha_r.min().item(), alpha_r.max().item()
                ))
                print("  alpha_t mean/min/max: {:.4f} / {:.4f} / {:.4f}".format(
                    alpha_t.mean().item(), alpha_t.min().item(), alpha_t.max().item()
                ))
                print("  beta_r  mean/min/max: {:.4f} / {:.4f} / {:.4f}".format(
                    beta_r.mean().item(), beta_r.min().item(), beta_r.max().item()
                ))
                print("  beta_t  mean/min/max: {:.4f} / {:.4f} / {:.4f}".format(
                    beta_t.mean().item(), beta_t.min().item(), beta_t.max().item()
                ))
                print("  shared_w mean:", shared_w.mean(dim=0).detach().cpu().tolist())
                print("  diff_w   mean:", diff_w.mean(dim=0).detach().cpu().tolist())
                print("  wr peak mean: {:.4f}, wt peak mean: {:.4f}".format(
                    wr.max(dim=1)[0].mean().item(), wt.max(dim=1)[0].mean().item()
                ))
                print("  target_conf mean: {:.4f}, std: {:.4f}".format(
                    target_conf.mean().item(), target_conf.std().item()
                ))
                print("  gate_stats mean:", gate_stats.mean(dim=0).detach().cpu().tolist())

                if prior_stats is not None:
                    print("  prior ambiguity mean: {:.4f} / {:.4f}".format(
                        prior_stats['ambiguity_r'].mean().item(),
                        prior_stats['ambiguity_t'].mean().item()
                    ))
                    print("  prior neg_count mean: {:.4f} / {:.4f}".format(
                        prior_stats['neg_count_r'].mean().item(),
                        prior_stats['neg_count_t'].mean().item()
                    ))
                    print("  prior neg_strength(norm) mean: {:.4f} / {:.4f}".format(
                        prior_stats['neg_strength_r'].mean().item(),
                        prior_stats['neg_strength_t'].mean().item()
                    ))
                    print("  prior risk_mean mean: {:.4f} / {:.4f}".format(
                        prior_stats['risk_mean_r'].mean().item(),
                        prior_stats['risk_mean_t'].mean().item()
                    ))
                    print("  prior risk_max mean: {:.4f} / {:.4f}".format(
                        prior_stats['risk_max_r'].mean().item(),
                        prior_stats['risk_max_t'].mean().item()
                    ))
                    if tq_r is not None and tq_t is not None:
                        print("  temporal_quality mean: {:.4f} / {:.4f}".format(
                            tq_r.mean().item(), tq_t.mean().item()
                        ))

                if (shared_w[:, 0].mean() - shared_w[:, 1].mean()).abs().item() < 1e-3 and \
                   (diff_w[:, 0].mean() - diff_w[:, 1].mean()).abs().item() < 1e-3:
                    print("  [Warning] modality competition is still nearly symmetric.")

        aux = {
            'shared_summary': common_sum,
            'search_weight_r': wr,
            'search_weight_t': wt,
            'target_confidence': target_conf,
            'gate_stats': gate_stats,
            'shared_w': shared_w,
            'diff_w': diff_w,
            'alpha_r': alpha_r.squeeze(-1).squeeze(-1),
            'alpha_t': alpha_t.squeeze(-1).squeeze(-1),
            'beta_r': beta_r.squeeze(-1).squeeze(-1),
            'beta_t': beta_t.squeeze(-1).squeeze(-1),
            'prior_stats_input': prior_stats,
        }
        return search_feat_r, search_feat_t, template_feat_r, template_feat_t, aux


class TDDTrack(nn.Module):
    def __init__(self, transformer, box_head, cfg, aux_loss=False, head_type="CORNER"):
        super().__init__()
        hidden_dim = transformer.embed_dim
        self.backbone = transformer
        self.box_head = box_head
        self.offset_range_factor = cfg.MODEL.CDA.OFFSET
        self.template_number = cfg.DATA.TEMPLATE.NUMBER

        self.decode_fuse_search = conv(hidden_dim * 2, hidden_dim)
        self.drm_module = DualMemoryModule(hidden_dim, cfg=cfg, input_dim=hidden_dim * 2)
        self.modal_fusion = TargetAwareSharedDiffResidual(hidden_dim)

        self.aux_loss = aux_loss
        self.head_type = head_type

        if head_type == "CORNER" or head_type == "CENTER":
            self.feat_sz_s = int(box_head.feat_sz)
            self.feat_len_s = int(box_head.feat_sz ** 2)

        self.rgb_prior = ModalityInterferencePrior(hidden_dim, feat_sz=self.feat_sz_s)
        self.tir_prior = ModalityInterferencePrior(hidden_dim, feat_sz=self.feat_sz_s)

        self.modal_fusion.debug = True
        self.modal_fusion.debug_interval = 20

        if self.aux_loss:
            self.box_head = _get_clones(self.box_head, 6)

    def forward(self, template: torch.Tensor, search: torch.Tensor, sequence_memory: Optional[dict] = None):
        out_dict = []

        rgb_temporal_state = None
        tir_temporal_state = None
        if sequence_memory is not None:
            rgb_temporal_state = sequence_memory.get('rgb_quality_state', None)
            tir_temporal_state = sequence_memory.get('tir_quality_state', None)

        for i in range(len(search)):
            x, aux_dict, len_zx = self.backbone(z=template, x=search[i], track_query_before=None)

            num_template_token = len_zx[0]
            num_search_token = len_zx[1]

            B, N, _ = x.size()
            temp_r = x[:, :N // 2, :]
            temp_t = x[:, N // 2:, :]

            search_feat_r = temp_r[:, -num_search_token:, :]
            search_feat_t = temp_t[:, -num_search_token:, :]
            template_feat_r = temp_r[:, :-num_search_token, :]
            template_feat_t = temp_t[:, :-num_search_token, :]

            rgb_prior = self.rgb_prior.extract_stats(
                search_feat_r, template_feat_r, temporal_state=rgb_temporal_state
            )
            tir_prior = self.tir_prior.extract_stats(
                search_feat_t, template_feat_t, temporal_state=tir_temporal_state
            )

            rgb_temporal_state = rgb_prior['temporal_state']
            tir_temporal_state = tir_prior['temporal_state']

            if sequence_memory is not None:
                sequence_memory['rgb_quality_state'] = rgb_temporal_state
                sequence_memory['tir_quality_state'] = tir_temporal_state

            # Keep raw interference prior as the main gate input;
            # temporal quality only provides auxiliary reliability control.
            prior_stats = {
                'ambiguity_r': rgb_prior['ambiguity'],
                'ambiguity_t': tir_prior['ambiguity'],
                'neg_count_r': rgb_prior['neg_count'],
                'neg_count_t': tir_prior['neg_count'],
                'neg_strength_r': rgb_prior['neg_strength_norm'],
                'neg_strength_t': tir_prior['neg_strength_norm'],
                'risk_mean_r': rgb_prior['risk_mean'],
                'risk_mean_t': tir_prior['risk_mean'],
                'risk_max_r': rgb_prior['risk_max'],
                'risk_max_t': tir_prior['risk_max'],
                'temporal_quality_r': rgb_prior['temporal_quality'],
                'temporal_quality_t': tir_prior['temporal_quality'],
            }

            search_feat_r, search_feat_t, template_feat_r, template_feat_t, fusion_aux = self.modal_fusion(
                search_feat_r, search_feat_t, template_feat_r, template_feat_t, prior_stats=prior_stats
            )

            fusion_aux.update({
                'rgb_quality_frame': rgb_prior['quality_frame'],
                'tir_quality_frame': tir_prior['quality_frame'],
                'rgb_quality_ema': rgb_prior['quality_ema'],
                'tir_quality_ema': tir_prior['quality_ema'],
                'rgb_temporal_quality': rgb_prior['temporal_quality'],
                'tir_temporal_quality': tir_prior['temporal_quality'],
                'rgb_quality_trend': rgb_prior['quality_trend'],
                'tir_quality_trend': tir_prior['quality_trend'],
                'rgb_bad_count': rgb_prior['bad_count'],
                'tir_bad_count': tir_prior['bad_count'],
            })

            feat_last = torch.cat([search_feat_r, search_feat_t], dim=-1)
            template_feat = torch.cat([template_feat_r, template_feat_t], dim=-1)

            out = self.forward_head(feat_last, template_feat, None, sequence_memory=sequence_memory)
            out.update(aux_dict)
            out.update(fusion_aux)
            out['backbone_feat'] = feat_last
            out_dict.append(out)
        return out_dict

    def forward_head(self, cat_feature, template_feature=None, gt_score_map=None, sequence_memory: Optional[dict] = None):
        opt = (cat_feature.unsqueeze(-1)).permute((0, 3, 2, 1)).contiguous()
        bs, Nq, C, HW = opt.size()
        opt_feat = opt.view(-1, C, self.feat_sz_s, self.feat_sz_s)
        opt_feat = self.decode_fuse_search(opt_feat)

        drm_aux = {
            'memory_feat': opt_feat,
            'pos_memory': None,
            'template_pos_memory': None,
            'pos_attn': None,
            'drm_gate': None,
            'drm_risk_map': None,
            'drm_counter_map': None,
            'drm_feature_suppress': None,
        }

        template_pos_memory = None
        online_pos_memory = None
        neg_memory_bank = None
        if sequence_memory is not None:
            online_pos_memory = sequence_memory.get('pos_memory', None)
            neg_memory_bank = sequence_memory.get('neg_memory_bank', None)

        if template_feature is not None:
            template_pos_memory = self.drm_module.project_positive_memory(template_feature)
            pos_memory = self.drm_module.merge_positive_memory(template_pos_memory, online_pos_memory)
            opt_feat, pos_attn = self.drm_module.fuse_positive_memory(opt_feat, pos_memory)
            drm_aux['memory_feat'] = opt_feat
            drm_aux['pos_memory'] = pos_memory
            drm_aux['template_pos_memory'] = template_pos_memory
            drm_aux['pos_attn'] = pos_attn
        elif online_pos_memory is not None:
            pos_memory = online_pos_memory
            if pos_memory.dim() == 1:
                pos_memory = pos_memory.unsqueeze(0)
            pos_memory = F.normalize(pos_memory, dim=-1)
            opt_feat, pos_attn = self.drm_module.fuse_positive_memory(opt_feat, pos_memory)
            drm_aux['memory_feat'] = opt_feat
            drm_aux['pos_memory'] = pos_memory
            drm_aux['pos_attn'] = pos_attn

        if neg_memory_bank is not None and len(neg_memory_bank) > 0:
            score_hint = gt_score_map if gt_score_map is not None else opt_feat.mean(dim=1, keepdim=True)
            opt_feat, neg_stats = self.drm_module.refine_with_negative_memory(opt_feat, score_hint, neg_memory_bank)
            drm_aux['memory_feat'] = opt_feat
            drm_aux.update(neg_stats)

        if self.head_type == "CORNER":
            pred_box, score_map = self.box_head(opt_feat, True)
            if neg_memory_bank is not None and len(neg_memory_bank) > 0:
                score_map, bias_stats = self.drm_module.apply_negative_bias(score_map, opt_feat, neg_memory_bank)
                drm_aux['drm_gate'] = bias_stats['drm_gate']
                drm_aux['drm_risk_map'] = bias_stats['drm_risk_map']
            outputs_coord = box_xyxy_to_cxcywh(pred_box)
            outputs_coord_new = outputs_coord.view(bs, Nq, 4)
            out = {'pred_boxes': outputs_coord_new, 'score_map': score_map}
            out.update(drm_aux)
            return out
        elif self.head_type == "CENTER":
            score_map_ctr, bbox, size_map, offset_map = self.box_head(opt_feat, gt_score_map)
            if neg_memory_bank is not None and len(neg_memory_bank) > 0:
                score_map_ctr, bias_stats = self.drm_module.apply_negative_bias(score_map_ctr, opt_feat, neg_memory_bank)
                drm_aux['drm_gate'] = bias_stats['drm_gate']
                drm_aux['drm_risk_map'] = bias_stats['drm_risk_map']
            outputs_coord = bbox
            outputs_coord_new = outputs_coord.view(bs, Nq, 4)
            out = {
                'pred_boxes': outputs_coord_new,
                'score_map': score_map_ctr,
                'size_map': size_map,
                'offset_map': offset_map
            }
            out.update(drm_aux)
            return out
        else:
            raise NotImplementedError


def build_tddtrack(cfg, training=True):
    current_dir = os.path.dirname(os.path.abspath(__file__))
    pretrained_path = os.path.join(current_dir, '../../../pretrained')

    if cfg.MODEL.PRETRAIN_FILE and not any(
        name in os.path.basename(cfg.MODEL.PRETRAIN_FILE) for name in ('TDDTrack', 'CADTrack')
    ) and training:
        pretrained = os.path.join(pretrained_path, cfg.MODEL.PRETRAIN_FILE)
        print('Load pretrained model from: ' + pretrained)
    else:
        pretrained = ''

    # Tracker checkpoints contain 'net'; the ViT-only loader expects 'model'.
    backbone_pretrained = '' if any(
        name in os.path.basename(pretrained) for name in ('OSTrack', 'DropTrack')
    ) else pretrained

    if cfg.MODEL.BACKBONE.TYPE == 'vit_base_patch16_224':
        backbone = vit_base_patch16_224(
            backbone_pretrained,
            drop_path_rate=cfg.TRAIN.DROP_PATH_RATE,
            add_cls_token=cfg.MODEL.BACKBONE.ADD_CLS_TOKEN,
            cross_loc=cfg.MODEL.BACKBONE.CROSS_LOC
        )
    else:
        raise NotImplementedError

    hidden_dim = backbone.embed_dim
    patch_start_index = 1
    backbone.finetune_track(cfg=cfg, patch_start_index=patch_start_index)
    box_head = build_box_head(cfg, hidden_dim)

    model = TDDTrack(backbone, box_head, cfg, aux_loss=False, head_type=cfg.MODEL.HEAD.TYPE)

    if training and ('OSTrack' in cfg.MODEL.PRETRAIN_FILE or 'DropTrack' in cfg.MODEL.PRETRAIN_FILE):
        checkpoint = torch.load(pretrained, map_location="cpu", weights_only=False)
        param_dict_rgbt = dict()
        if 'DropTrack' in cfg.MODEL.PRETRAIN_FILE:
            for k, v in checkpoint['net'].items():
                if k in ['box_head.conv1_ctr.0.weight', 'box_head.conv1_offset.0.weight', 'box_head.conv1_size.0.weight']:
                    v = v
                elif 'pos_embed_x' in k:
                    v = resize_pos_embed(v, 16, 16) + checkpoint['net']['backbone.temporal_pos_embed_x']
                elif 'pos_embed_z' in k:
                    v = resize_pos_embed(v, 8, 8) + checkpoint['net']['backbone.temporal_pos_embed_z']
                param_dict_rgbt[k] = v
        else:
            param_dict_rgbt = checkpoint['net']
        missing_keys, unexpected_keys = model.load_state_dict(param_dict_rgbt, strict=False)
        print('Load pretrained model from: ' + cfg.MODEL.PRETRAIN_FILE)
        print('missing_keys, unexpected_keys', missing_keys, unexpected_keys)
    return model


def resize_pos_embed(posemb, hight, width):
    posemb_grid = posemb[0, :]
    gs_old = int(math.sqrt(len(posemb_grid)))
    print('Resized position embedding from size:{} to new token with height:{} width: {}'.format(
        posemb_grid.shape, hight, width
    ))
    posemb_grid = posemb_grid.reshape(1, gs_old, gs_old, -1).permute(0, 3, 1, 2)
    posemb_grid = F.interpolate(posemb_grid, size=(hight, width), mode='bilinear')
    posemb_grid = posemb_grid.permute(0, 2, 3, 1).reshape(1, hight * width, -1)
    return posemb_grid
