import math
import os

import torch
from torch import nn
from torch.nn.modules.transformer import _get_clones
import torch.nn.functional as F

from lib.models.layers.head import build_box_head, conv
from lib.models.tddtrack.vit_care import vit_base_patch16_224
from lib.utils.box_ops import box_xyxy_to_cxcywh


class TDDTrack(nn.Module):
    def __init__(self, transformer, box_head, cfg, aux_loss=False, head_type="CORNER"):
        super().__init__()
        hidden_dim = transformer.embed_dim
        self.backbone = transformer
        self.box_head = box_head
        self.offset_range_factor = cfg.MODEL.CDA.OFFSET
        self.template_number = cfg.DATA.TEMPLATE.NUMBER

        self.decode_fuse_search = conv(hidden_dim * 2, hidden_dim)
        self.aux_loss = aux_loss
        self.head_type = head_type

        if head_type == "CORNER" or head_type == "CENTER":
            self.feat_sz_s = int(box_head.feat_sz)
            self.feat_len_s = int(box_head.feat_sz ** 2)

        if self.aux_loss:
            self.box_head = _get_clones(self.box_head, 6)

        # Reference Region Guided Selector (RRG-Selector)
        self.selector_topk = getattr(getattr(cfg.MODEL, 'CDA', cfg.MODEL), 'SELECTOR_TOPK', 7)
        self.selector_lambda = float(getattr(getattr(cfg.MODEL, 'CDA', cfg.MODEL), 'SELECTOR_LAMBDA', 0.4))
        self.selector_tau = float(getattr(getattr(cfg.MODEL, 'CDA', cfg.MODEL), 'SELECTOR_TAU', 10.0))
        self.selector_update_alpha = float(getattr(getattr(cfg.MODEL, 'CDA', cfg.MODEL), 'SELECTOR_UPDATE_ALPHA', 0.15))
        selector_dim = int(getattr(getattr(cfg.MODEL, 'CDA', cfg.MODEL), 'SELECTOR_DIM', max(hidden_dim // 3, 128)))

        self.selector_obj_proj = nn.Linear(hidden_dim, selector_dim)
        self.selector_bg_proj = nn.Linear(hidden_dim * 4, selector_dim)
        self.selector_mlp = nn.Sequential(
            nn.Linear(selector_dim * 4 + 6, selector_dim),
            nn.ReLU(inplace=True),
            nn.Linear(selector_dim, 1)
        )

    def forward(self, template: torch.Tensor, search: torch.Tensor):
        out_dict = []

        for i in range(len(search)):
            x, aux_dict, len_zx = self.backbone(
                z=template,
                x=search[i],
                track_query_before=None
            )

            num_search_token = len_zx[1]

            B, N, _ = x.size()
            temp_r = x[:, :N // 2, :]
            temp_x = x[:, N // 2:, :]

            search_feat_r = temp_r[:, -num_search_token:, :]
            search_feat_x = temp_x[:, -num_search_token:, :]

            feat_last = torch.cat([search_feat_r, search_feat_x], dim=-1)

            out = self.forward_head(feat_last, None)
            out.update(aux_dict)
            out['backbone_feat'] = feat_last
            out_dict.append(out)

        return out_dict

    def _build_feat_map(self, cat_feature):
        opt = (cat_feature.unsqueeze(-1)).permute((0, 3, 2, 1)).contiguous()
        bs, Nq, C, HW = opt.size()
        opt_feat = opt.view(-1, C, self.feat_sz_s, self.feat_sz_s)
        opt_feat = self.decode_fuse_search(opt_feat)
        return opt_feat, bs, Nq

    def _decode_topk_boxes(self, score_map, size_map, offset_map, topk_idx):
        """Decode top-k boxes directly from center head outputs.
        Returns normalized cxcywh boxes with shape (B, K, 4).
        """
        B, _, H, W = score_map.shape
        flat_idx = topk_idx
        ys = torch.div(flat_idx, W, rounding_mode='floor')
        xs = flat_idx % W

        size_flat = size_map.flatten(2).permute(0, 2, 1).contiguous()  # (B, HW, 2)
        offset_flat = offset_map.flatten(2).permute(0, 2, 1).contiguous()  # (B, HW, 2)
        gather2 = flat_idx.unsqueeze(-1).expand(-1, -1, 2)
        wh = size_flat.gather(1, gather2)
        offset = offset_flat.gather(1, gather2)

        # center on feature grid -> normalized image coordinates
        cx = (xs.unsqueeze(-1).float() + offset[..., 0:1]) / float(W)
        cy = (ys.unsqueeze(-1).float() + offset[..., 1:2]) / float(H)
        boxes = torch.cat([cx, cy, wh], dim=-1)
        boxes = boxes.clamp(min=0.0, max=1.0)
        return boxes

    def _topk_candidates(self, score_map, size_map, offset_map, topk=None):
        if topk is None:
            topk = self.selector_topk
        flat_scores = score_map.flatten(1)
        topk = min(topk, flat_scores.shape[1])
        topk_scores, topk_idx = torch.topk(flat_scores, k=topk, dim=1)
        candidate_boxes = self._decode_topk_boxes(score_map, size_map, offset_map, topk_idx)
        return candidate_boxes, topk_scores, topk_idx

    def _xyxy_to_index(self, xyxy, feat_h, feat_w):
        x1 = torch.floor(xyxy[..., 0] * feat_w).long().clamp(0, feat_w - 1)
        y1 = torch.floor(xyxy[..., 1] * feat_h).long().clamp(0, feat_h - 1)
        x2 = torch.ceil(xyxy[..., 2] * feat_w).long().clamp(1, feat_w)
        y2 = torch.ceil(xyxy[..., 3] * feat_h).long().clamp(1, feat_h)
        x2 = torch.maximum(x2, x1 + 1)
        y2 = torch.maximum(y2, y1 + 1)
        return x1, y1, x2, y2

    def _pool_boxes(self, feat_map, boxes_cxcywh):
        # feat_map: (B, C, H, W), boxes_cxcywh: (B, K, 4) normalized
        B, C, H, W = feat_map.shape
        K = boxes_cxcywh.shape[1]
        xyxy = torch.zeros_like(boxes_cxcywh)
        xyxy[..., 0] = boxes_cxcywh[..., 0] - 0.5 * boxes_cxcywh[..., 2]
        xyxy[..., 1] = boxes_cxcywh[..., 1] - 0.5 * boxes_cxcywh[..., 3]
        xyxy[..., 2] = boxes_cxcywh[..., 0] + 0.5 * boxes_cxcywh[..., 2]
        xyxy[..., 3] = boxes_cxcywh[..., 1] + 0.5 * boxes_cxcywh[..., 3]
        xyxy = xyxy.clamp(0.0, 1.0)
        x1, y1, x2, y2 = self._xyxy_to_index(xyxy, H, W)

        pooled = []
        for b in range(B):
            pooled_b = []
            for k in range(K):
                patch = feat_map[b:b + 1, :, y1[b, k]:y2[b, k], x1[b, k]:x2[b, k]]
                pooled_b.append(patch.mean(dim=(2, 3)).squeeze(0))
            pooled.append(torch.stack(pooled_b, dim=0))
        return torch.stack(pooled, dim=0)

    def _build_reference_regions(self, boxes_cxcywh):
        cx, cy, w, h = boxes_cxcywh.unbind(-1)
        alpha = 0.75
        beta = 1.2
        gamma = 0.5
        regions = []
        # up, down, left, right
        regions.append(torch.stack([cx, cy - alpha * h, beta * w, gamma * h], dim=-1))
        regions.append(torch.stack([cx, cy + alpha * h, beta * w, gamma * h], dim=-1))
        regions.append(torch.stack([cx - alpha * w, cy, gamma * w, beta * h], dim=-1))
        regions.append(torch.stack([cx + alpha * w, cy, gamma * w, beta * h], dim=-1))
        regions = torch.stack(regions, dim=2)  # (B, K, 4, 4)
        regions[..., 0:2] = regions[..., 0:2].clamp(0.0, 1.0)
        regions[..., 2:4] = regions[..., 2:4].clamp(min=1e-4, max=1.0)
        return regions

    def _extract_bg_descriptor(self, feat_map, boxes_cxcywh):
        # boxes: (B, K, 4) -> (B, K, 4C)
        regions = self._build_reference_regions(boxes_cxcywh)
        B, K, _, _ = regions.shape
        region_desc = []
        for ridx in range(4):
            pooled = self._pool_boxes(feat_map, regions[:, :, ridx, :])
            region_desc.append(pooled)
        return torch.cat(region_desc, dim=-1)

    def extract_reference_descriptor(self, feat_map, ref_boxes_cxcywh):
        if ref_boxes_cxcywh.dim() == 2:
            ref_boxes_cxcywh = ref_boxes_cxcywh.unsqueeze(1)
        return self._extract_bg_descriptor(feat_map, ref_boxes_cxcywh).squeeze(1)

    def score_candidates(self, feat_map, candidate_boxes, ref_descriptor=None):
        # feat_map: (B, C, H, W); candidate_boxes: (B, K, 4); ref_descriptor: (B, 4C)
        if candidate_boxes.dim() == 2:
            candidate_boxes = candidate_boxes.unsqueeze(1)
        obj_feat = self._pool_boxes(feat_map, candidate_boxes)
        cand_bg = self._extract_bg_descriptor(feat_map, candidate_boxes)
        B, K, _ = obj_feat.shape

        if ref_descriptor is None:
            ref_descriptor = cand_bg.new_zeros(B, cand_bg.shape[-1])
        ref_bg = ref_descriptor.unsqueeze(1).expand(-1, K, -1)

        obj_proj = self.selector_obj_proj(obj_feat)
        cand_bg_proj = self.selector_bg_proj(cand_bg)
        ref_bg_proj = self.selector_bg_proj(ref_bg)
        diff_bg_proj = torch.abs(cand_bg_proj - ref_bg_proj)
        geom = torch.cat([
            candidate_boxes,
            candidate_boxes[..., 0:1] - 0.5,
            candidate_boxes[..., 1:2] - 0.5
        ], dim=-1)

        selector_in = torch.cat([obj_proj, cand_bg_proj, ref_bg_proj, diff_bg_proj, geom], dim=-1)
        selector_scores = self.selector_mlp(selector_in).squeeze(-1)
        return selector_scores

    def combine_candidate_scores(self, base_scores, selector_scores):
        if selector_scores is None:
            return base_scores
        selector_scores = selector_scores - selector_scores.mean(dim=1, keepdim=True)
        return base_scores + self.selector_lambda * selector_scores

    def forward_head(self, cat_feature, gt_score_map=None):
        opt_feat, bs, Nq = self._build_feat_map(cat_feature)

        if self.head_type == "CORNER":
            pred_box, score_map = self.box_head(opt_feat, True)
            outputs_coord = box_xyxy_to_cxcywh(pred_box)
            outputs_coord_new = outputs_coord.view(bs, Nq, 4)
            out = {
                'pred_boxes': outputs_coord_new,
                'score_map': score_map,
                'search_feat_map': opt_feat,
            }
            return out

        elif self.head_type == "CENTER":
            score_map_ctr, bbox, size_map, offset_map = self.box_head(opt_feat, gt_score_map)
            outputs_coord_new = bbox.view(bs, Nq, 4)
            candidate_boxes, candidate_base_scores, candidate_indices = self._topk_candidates(
                score_map_ctr, size_map, offset_map, self.selector_topk
            )
            out = {
                'pred_boxes': outputs_coord_new,
                'score_map': score_map_ctr,
                'size_map': size_map,
                'offset_map': offset_map,
                'search_feat_map': opt_feat,
                'candidate_boxes': candidate_boxes,
                'candidate_base_scores': candidate_base_scores,
                'candidate_indices': candidate_indices,
            }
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
            cross_loc=cfg.MODEL.BACKBONE.CROSS_LOC,
        )
    else:
        raise NotImplementedError

    hidden_dim = backbone.embed_dim
    patch_start_index = 1

    backbone.finetune_track(cfg=cfg, patch_start_index=patch_start_index)

    box_head = build_box_head(cfg, hidden_dim)

    model = TDDTrack(
        backbone,
        box_head,
        cfg,
        aux_loss=False,
        head_type=cfg.MODEL.HEAD.TYPE,
    )

    if training and (
        'OSTrack' in cfg.MODEL.PRETRAIN_FILE or 'DropTrack' in cfg.MODEL.PRETRAIN_FILE
    ):
        checkpoint = torch.load(pretrained, map_location="cpu", weights_only=False)
        param_dict_rgbt = dict()

        if 'DropTrack' in cfg.MODEL.PRETRAIN_FILE:
            for k, v in checkpoint["net"].items():
                if k in [
                    'box_head.conv1_ctr.0.weight',
                    'box_head.conv1_offset.0.weight',
                    'box_head.conv1_size.0.weight'
                ]:
                    v = v
                elif 'pos_embed_x' in k:
                    v = resize_pos_embed(v, 16, 16) + checkpoint["net"]['backbone.temporal_pos_embed_x']
                elif 'pos_embed_z' in k:
                    v = resize_pos_embed(v, 8, 8) + checkpoint["net"]['backbone.temporal_pos_embed_z']
                else:
                    v = v
                param_dict_rgbt[k] = v
        else:
            param_dict_rgbt = checkpoint["net"]

        missing_keys, unexpected_keys = model.load_state_dict(param_dict_rgbt, strict=False)
        print('Load pretrained model from: ' + cfg.MODEL.PRETRAIN_FILE)
        print('missing_keys, unexpected_keys', missing_keys, unexpected_keys)

    return model


def resize_pos_embed(posemb, hight, width):
    posemb_grid = posemb[0, :]

    gs_old = int(math.sqrt(len(posemb_grid)))
    print(
        'Resized position embedding from size:{} to new token with height:{} width: {}'.format(
            posemb_grid.shape, hight, width
        )
    )
    posemb_grid = posemb_grid.reshape(1, gs_old, gs_old, -1).permute(0, 3, 1, 2)
    posemb_grid = F.interpolate(posemb_grid, size=(hight, width), mode='bilinear')
    posemb_grid = posemb_grid.permute(0, 2, 3, 1).reshape(1, hight * width, -1)
    return posemb_grid
