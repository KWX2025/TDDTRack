
import os
import math
import cv2
import numpy as np
import torch
import torch.nn.functional as F

from . import BaseActor
from lib.utils.box_ops import box_cxcywh_to_xyxy, box_xywh_to_xyxy
from ...utils.heapmap_utils import generate_heatmap
from lib.train.admin import multigpu


class TDDTRACKActor(BaseActor):
    def __init__(self, net, objective, loss_weight, settings, cfg=None):
        super().__init__(net, objective)
        self.loss_weight = loss_weight
        self.settings = settings
        self.bs = self.settings.batchsize
        self.cfg = cfg

        self.global_step = 0
        self.debug_enabled = getattr(cfg.TRAIN, "DRM_DEBUG", False) if cfg is not None else False
        self.debug_interval = getattr(cfg.TRAIN, "DRM_DEBUG_INTERVAL", 50) if cfg is not None else 200
        self.debug_root = getattr(cfg.TRAIN, "DRM_DEBUG_DIR", "train_drm_debug") if cfg is not None else "train_drm_debug"
        self.debug_max_neg_vis = getattr(cfg.TRAIN, "DRM_DEBUG_MAX_NEG", 3) if cfg is not None else 3

        os.makedirs(self.debug_root, exist_ok=True)

        self.pixel_mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        self.pixel_std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    def fix_bns(self):
        net = self.net.module if multigpu.is_multi_gpu(self.net) else self.net
        net.box_head.apply(self.fix_bn)

    def fix_bn(self, m):
        classname = m.__class__.__name__
        if classname.find('BatchNorm') != -1:
            m.eval()

    def __call__(self, data):
        self.global_step += 1
        out_dict = self.forward_pass(data)
        loss, status = self.compute_losses(out_dict, data)
        return loss, status

    @staticmethod
    def _move_state_dict(state_dict, device):
        if state_dict is None:
            return None
        return {k: v.to(device) for k, v in state_dict.items()}

    @staticmethod
    def _detach_state_dict(state_dict):
        if state_dict is None:
            return None
        return {k: v.detach() for k, v in state_dict.items()}

    def forward_pass(self, data):
        template_list = []
        search_list = []

        for i in range(self.settings.num_template):
            template_img = data['template_images'][i].view(
                -1, *data['template_images'].shape[2:]
            )
            template_list.append(template_img)

        for i in range(self.settings.num_search):
            search_img = data['search_images'][i].view(
                -1, *data['search_images'].shape[2:]
            )
            search_list.append(search_img)

        net = self.net.module if multigpu.is_multi_gpu(self.net) else self.net
        out_dict = []
        pos_memory_bank = [None for _ in range(self.bs)]
        neg_memory_bank = [[] for _ in range(self.bs)]

        # 新增：跨 search frame 维护 batch 级时序质量状态
        rgb_quality_state = None
        tir_quality_state = None

        for search_img in search_list:
            seq_memory = {
                'pos_memory': None,
                'neg_memory_bank': None,
                'rgb_quality_state': self._move_state_dict(rgb_quality_state, search_img.device),
                'tir_quality_state': self._move_state_dict(tir_quality_state, search_img.device),
            }

            if any(mem is not None for mem in pos_memory_bank):
                seed = []
                for b in range(self.bs):
                    if pos_memory_bank[b] is None:
                        seed.append(torch.zeros(net.drm_module.dim, device=search_img.device, dtype=search_img.dtype))
                    else:
                        seed.append(pos_memory_bank[b].to(search_img.device))
                seq_memory['pos_memory'] = torch.stack(seed, dim=0)

            if any(len(bank) > 0 for bank in neg_memory_bank):
                merged_neg_bank = []
                for bank in neg_memory_bank:
                    for item in bank:
                        merged_neg_bank.append(item)
                seq_memory['neg_memory_bank'] = merged_neg_bank
            else:
                seq_memory['neg_memory_bank'] = []

            pred = self.net(template=template_list, search=[search_img], sequence_memory=seq_memory)[0]
            out_dict.append(pred)

            # 接住模型内部更新后的时序质量状态，供下一张 search frame 继续用
            rgb_quality_state = self._detach_state_dict(seq_memory.get('rgb_quality_state', None))
            tir_quality_state = self._detach_state_dict(seq_memory.get('tir_quality_state', None))

            drm_module = getattr(net, 'drm_module', None)
            if drm_module is not None and 'memory_feat' in pred and 'score_map' in pred:
                peak_dict = drm_module.extract_peak_features(
                    pred['score_map'].detach(),
                    pred['memory_feat'].detach(),
                    topk=drm_module.topk
                )
                pos_seed = pred.get('pos_memory', None)
                template_seed = pred.get('template_pos_memory', None)
                for b in range(self.bs):
                    main_feat = peak_dict['features'][b, 0]
                    main_score = peak_dict['scores'][b, 0]
                    if pos_memory_bank[b] is None:
                        if pos_seed is not None:
                            pos_memory_bank[b] = pos_seed[b].detach()
                        else:
                            pos_memory_bank[b] = main_feat.detach()
                    neg_events = drm_module.select_negative_events(
                        peak_dict,
                        sample_index=b,
                        pos_memory=pos_memory_bank[b],
                    )
                    if len(neg_events) > 0:
                        neg_memory_bank[b] = drm_module.update_negative_memory(neg_memory_bank[b], neg_events)
                    else:
                        neg_memory_bank[b] = drm_module.age_negative_memory(neg_memory_bank[b])
                    tmp_seed_b = template_seed[b] if template_seed is not None else None
                    pos_memory_bank[b] = drm_module.update_positive_memory(
                        pos_memory_bank[b],
                        main_feat,
                        main_score,
                        template_pos_memory=tmp_seed_b,
                    )

        return out_dict

    def compute_losses(self, pred_dict, gt_dict, return_status=True):
        total_status = {}
        device = gt_dict['search_anno'].device
        total_loss = torch.tensor(0., dtype=torch.float, device=device)

        net = self.net.module if multigpu.is_multi_gpu(self.net) else self.net
        drm_module = getattr(net, 'drm_module', None)

        gt_gaussian_maps_list = generate_heatmap(
            gt_dict['search_anno'],
            self.cfg.DATA.SEARCH.SIZE,
            self.cfg.MODEL.BACKBONE.STRIDE
        )

        pos_memory_bank = [None for _ in range(self.bs)]
        neg_memory_bank = [[] for _ in range(self.bs)]

        total_drm_loss = torch.tensor(0., dtype=torch.float, device=device)
        total_drm_count = 0
        total_neg_events = 0

        for i in range(len(pred_dict)):
            loss_dict = {}

            gt_bbox = gt_dict['search_anno'][i]
            gt_gaussian_maps = gt_gaussian_maps_list[i].unsqueeze(1)

            pred_boxes = pred_dict[i]['pred_boxes']
            if torch.isnan(pred_boxes).any():
                raise ValueError("Network outputs is NAN! Stop Training")

            num_queries = pred_boxes.size(1)

            pred_boxes_vec = box_cxcywh_to_xyxy(pred_boxes).view(-1, 4)
            gt_boxes_vec = box_xywh_to_xyxy(gt_bbox)[:, None, :].repeat(1, num_queries, 1).view(-1, 4)
            gt_boxes_vec = gt_boxes_vec.clamp(min=0.0, max=1.0)

            try:
                giou_loss, iou = self.objective['giou'](pred_boxes_vec, gt_boxes_vec)
            except Exception:
                giou_loss = torch.tensor(0.0, device=pred_boxes.device)
                iou = torch.tensor(0.0, device=pred_boxes.device)

            loss_dict['giou'] = giou_loss
            l1_loss = self.objective['l1'](pred_boxes_vec, gt_boxes_vec)
            loss_dict['l1'] = l1_loss

            if 'score_map' in pred_dict[i]:
                location_loss = self.objective['focal'](
                    pred_dict[i]['score_map'],
                    gt_gaussian_maps
                )
            else:
                location_loss = torch.tensor(0.0, device=pred_boxes.device)

            loss_dict['focal'] = location_loss

            if drm_module is not None and 'memory_feat' in pred_dict[i] and 'score_map' in pred_dict[i]:
                peak_dict = drm_module.extract_peak_features(
                    pred_dict[i]['score_map'].detach(),
                    pred_dict[i]['memory_feat'],
                    topk=drm_module.topk
                )

                pos_seed = pred_dict[i].get('pos_memory', None)
                template_seed = pred_dict[i].get('template_pos_memory', None)

                for b in range(pred_boxes.size(0)):
                    main_feat = peak_dict['features'][b, 0]
                    main_score = peak_dict['scores'][b, 0]

                    if pos_memory_bank[b] is None:
                        if pos_seed is not None:
                            pos_memory_bank[b] = pos_seed[b].detach()
                        else:
                            pos_memory_bank[b] = main_feat.detach()

                    if len(neg_memory_bank[b]) > 0:
                        drm_loss = drm_module.contrastive_drm_loss(
                            anchor_feat=main_feat,
                            pos_memory=pos_memory_bank[b],
                            neg_bank=neg_memory_bank[b],
                        )
                        drm_loss = drm_loss.mean()
                        total_drm_loss = total_drm_loss + drm_loss
                        total_drm_count += 1

                    neg_events = drm_module.select_negative_events(
                        peak_dict,
                        sample_index=b,
                        pos_memory=pos_memory_bank[b],
                    )
                    total_neg_events += len(neg_events)

                    if len(neg_events) > 0:
                        neg_memory_bank[b] = drm_module.update_negative_memory(
                            neg_memory_bank[b], neg_events
                        )
                    else:
                        neg_memory_bank[b] = drm_module.age_negative_memory(neg_memory_bank[b])

                    tmp_seed_b = template_seed[b] if template_seed is not None else None
                    pos_memory_bank[b] = drm_module.update_positive_memory(
                        pos_memory_bank[b],
                        main_feat,
                        main_score,
                        template_pos_memory=tmp_seed_b,
                    )

                    if (
                            self.debug_enabled
                            and (self.global_step % self.debug_interval == 0)
                            and (len(neg_events) > 0)
                    ):
                        print(f"[DRM_DEBUG] step={self.global_step} frame={i} batch={b} neg_events={len(neg_events)}")
                        try:
                            print(f"[DRM_DEBUG] first neg event: {neg_events[0]}")
                        except Exception:
                            pass

                        self._save_drm_debug(
                            gt_dict=gt_dict,
                            pred_dict=pred_dict[i],
                            frame_idx=i,
                            batch_idx=b,
                            peak_dict=peak_dict,
                            neg_events=neg_events,
                            pos_memory=pos_memory_bank[b],
                            neg_memory_bank=neg_memory_bank[b],
                        )

            loss = sum(
                loss_dict[k] * self.loss_weight[k]
                for k in loss_dict.keys()
                if k in self.loss_weight
            )
            total_loss += loss

            if return_status:
                mean_iou = iou.detach().mean()
                total_status.update({
                    f"{i}frame_Loss/total": loss.item(),
                    f"{i}frame_Loss/giou": giou_loss.item(),
                    f"{i}frame_Loss/l1": l1_loss.item(),
                    f"{i}frame_Loss/location": location_loss.item(),
                    f"{i}frame_IoU": mean_iou.item()
                })

        if total_drm_count > 0:
            drm_loss = total_drm_loss / total_drm_count
            drm_weight = self.loss_weight.get('drm_contrast', 0.1)
            total_loss = total_loss + drm_weight * drm_loss
            if return_status:
                total_status['Loss/drm_contrast'] = drm_loss.item()
                total_status['Loss/drm_active_pairs'] = float(total_drm_count)
        elif return_status:
            total_status['Loss/drm_contrast'] = 0.0
            total_status['Loss/drm_active_pairs'] = 0.0

        if return_status:
            total_status['Memory/neg_events'] = float(total_neg_events)
            total_status['Memory/neg_nonempty_batch'] = float(
                sum(1 for bank in neg_memory_bank if len(bank) > 0)
            )
            return total_loss, total_status
        else:
            return total_loss

    # =========================================================
    # Visualization helpers
    # =========================================================
    def _denorm_image(self, img_t):
        """
        support 3ch / 6ch
        """
        if img_t.dim() != 3:
            raise ValueError(f"_denorm_image expects (C,H,W), got {tuple(img_t.shape)}")

        c = img_t.shape[0]

        # if 6ch, visualize first 3ch
        if c >= 6:
            img_t = img_t[:3]
            c = 3
        elif c > 3:
            img_t = img_t[:3]
            c = 3

        if c == 3:
            mean = self.pixel_mean.to(img_t.device)
            std = self.pixel_std.to(img_t.device)
            img = img_t * std + mean
        elif c == 1:
            img = img_t.repeat(3, 1, 1)
        elif c == 2:
            img = torch.cat([img_t, img_t[:1]], dim=0)
        else:
            img = img_t[:3]

        img = img.clamp(0, 1)
        img = (img * 255.0).byte().permute(1, 2, 0).cpu().numpy()
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        return img

    def _xywh_norm_to_xyxy_px(self, box_xywh, H, W):
        x, y, w, h = box_xywh
        x1 = int(round(x * W))
        y1 = int(round(y * H))
        x2 = int(round((x + w) * W))
        y2 = int(round((y + h) * H))
        return [x1, y1, x2, y2]

    def _cxcywh_norm_to_xyxy_px(self, box_cxcywh, H, W):
        cx, cy, bw, bh = box_cxcywh
        x1 = int(round((cx - bw / 2.0) * W))
        y1 = int(round((cy - bh / 2.0) * H))
        x2 = int(round((cx + bw / 2.0) * W))
        y2 = int(round((cy + bh / 2.0) * H))
        return [x1, y1, x2, y2]

    def _clip_box(self, box, H, W):
        x1, y1, x2, y2 = box
        x1 = max(0, min(W - 1, x1))
        y1 = max(0, min(H - 1, y1))
        x2 = max(0, min(W - 1, x2))
        y2 = max(0, min(H - 1, y2))
        if x2 <= x1:
            x2 = min(W - 1, x1 + 1)
        if y2 <= y1:
            y2 = min(H - 1, y1 + 1)
        return [x1, y1, x2, y2]

    def _heatmap_to_color(self, score_map):
        sm = score_map.detach().float().cpu()
        sm = sm - sm.min()
        if sm.max() > 1e-6:
            sm = sm / sm.max()
        sm = (sm.numpy() * 255.0).astype(np.uint8)
        heat = cv2.applyColorMap(sm, cv2.COLORMAP_JET)
        return heat

    def _event_xy_from_peakdict(self, peak_dict, batch_idx, event):
        for key in ['coord', 'coords', 'xy', 'center']:
            if isinstance(event, dict) and key in event:
                coord = event[key]
                if isinstance(coord, torch.Tensor):
                    coord = coord.detach().cpu().tolist()
                if isinstance(coord, (list, tuple)) and len(coord) >= 2:
                    return float(coord[0]), float(coord[1])

        peak_idx = None
        for key in ['peak_index', 'index', 'idx']:
            if isinstance(event, dict) and key in event:
                peak_idx = int(event[key])
                break

        if peak_idx is not None and 'coords' in peak_dict:
            coord = peak_dict['coords'][batch_idx, peak_idx]
            return float(coord[0].item()), float(coord[1].item())

        return None

    def _peak_xy(self, peak_dict, batch_idx, peak_idx):
        if 'coords' in peak_dict:
            coord = peak_dict['coords'][batch_idx, peak_idx]
            return float(coord[0].item()), float(coord[1].item())
        return None

    def _feat_to_img_xy(self, x_feat, y_feat, H, W, score_map_h, score_map_w):
        x = int(round(x_feat / max(score_map_w - 1, 1) * (W - 1)))
        y = int(round(y_feat / max(score_map_h - 1, 1) * (H - 1)))
        return x, y

    def _draw_box(self, img, box, color, text=None, thickness=2):
        x1, y1, x2, y2 = box
        cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
        if text is not None:
            cv2.putText(
                img, text, (x1, max(0, y1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA
            )

    def _draw_point(self, img, pt, color, text=None, radius=4):
        x, y = pt
        cv2.circle(img, (x, y), radius, color, -1)
        if text is not None:
            cv2.putText(
                img, text, (x + 4, max(0, y - 4)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA
            )

    def _safe_get_main_peak_xy(self, peak_dict, batch_idx, H, W, score_h, score_w):
        main_xy = self._peak_xy(peak_dict, batch_idx, 0)
        if main_xy is None:
            return None
        mx, my = self._feat_to_img_xy(main_xy[0], main_xy[1], H, W, score_h, score_w)
        return (mx, my)

    def _safe_get_neg_boxes(self, neg_events, peak_dict, batch_idx, pred_box, H, W, score_h, score_w):
        neg_boxes = []
        max_show = min(len(neg_events), self.debug_max_neg_vis)

        bw = max(12, pred_box[2] - pred_box[0])
        bh = max(12, pred_box[3] - pred_box[1])

        for k in range(max_show):
            ev = neg_events[k]
            peak_xy = self._event_xy_from_peakdict(peak_dict, batch_idx, ev)

            if peak_xy is None:
                continue

            px, py = self._feat_to_img_xy(peak_xy[0], peak_xy[1], H, W, score_h, score_w)

            neg_box = [px - bw // 2, py - bh // 2, px + bw // 2, py + bh // 2]
            neg_box = self._clip_box(neg_box, H, W)

            neg_boxes.append({
                "point": (px, py),
                "box": neg_box,
                "event": ev
            })

        return neg_boxes

    def _save_drm_debug(self, gt_dict, pred_dict, frame_idx, batch_idx, peak_dict, neg_events, pos_memory,
                        neg_memory_bank):
        """
        one image:
        GT  : green
        Pred: yellow
        POS : cyan
        NEG : red

        只要当前帧有 neg_events，就至少保存一张图。
        即使 neg_boxes 解析失败，也会保存图和日志，方便排查。
        """
        try:
            save_dir = os.path.join(
                self.debug_root,
                f"step_{self.global_step:06d}",
                f"frame_{frame_idx:02d}"
            )
            os.makedirs(save_dir, exist_ok=True)

            search_img_t = gt_dict['search_images'][frame_idx][batch_idx]
            search_img = self._denorm_image(search_img_t)
            H, W = search_img.shape[:2]

            # GT
            gt_box_xywh = gt_dict['search_anno'][frame_idx][batch_idx].detach().cpu().tolist()
            gt_box = self._xywh_norm_to_xyxy_px(gt_box_xywh, H, W)
            gt_box = self._clip_box(gt_box, H, W)

            # Pred
            pred_box = pred_dict['pred_boxes'][batch_idx, 0].detach().cpu().tolist()
            pred_box = self._cxcywh_norm_to_xyxy_px(pred_box, H, W)
            pred_box = self._clip_box(pred_box, H, W)

            # score map
            score_map = pred_dict['score_map'][batch_idx, 0] if pred_dict['score_map'].dim() == 4 else \
            pred_dict['score_map'][batch_idx]
            score_h, score_w = score_map.shape[-2], score_map.shape[-1]

            # current positive position
            main_pt = self._safe_get_main_peak_xy(peak_dict, batch_idx, H, W, score_h, score_w)

            # current negative positions
            neg_boxes = self._safe_get_neg_boxes(
                neg_events=neg_events,
                peak_dict=peak_dict,
                batch_idx=batch_idx,
                pred_box=pred_box,
                H=H,
                W=W,
                score_h=score_h,
                score_w=score_w
            )

            print(
                f"[DRM_DEBUG] step={self.global_step} frame={frame_idx} batch={batch_idx} neg_events={len(neg_events)} neg_boxes={len(neg_boxes)}")

            vis_img = search_img.copy()

            # GT = green
            self._draw_box(vis_img, gt_box, (0, 255, 0), "GT", 2)

            # Pred = yellow
            self._draw_box(vis_img, pred_box, (0, 255, 255), "Pred", 2)

            # POS = cyan
            if main_pt is not None:
                self._draw_point(vis_img, main_pt, (255, 255, 0), "POS", 5)

            # NEG = red
            for idx, item in enumerate(neg_boxes):
                self._draw_point(vis_img, item["point"], (0, 0, 255), f"NEG{idx}", 4)
                self._draw_box(vis_img, item["box"], (0, 0, 255), None, 2)

            title = f"step={self.global_step} frame={frame_idx} batch={batch_idx} neg_evt={len(neg_events)} neg_box={len(neg_boxes)} bank={len(neg_memory_bank)}"
            cv2.putText(
                vis_img, title, (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA
            )

            # 无论有没有 neg_boxes，都保存这张图
            cv2.imwrite(os.path.join(save_dir, f"b{batch_idx}_all_in_one.jpg"), vis_img)

            # overlay heatmap
            heat = self._heatmap_to_color(score_map)
            heat = cv2.resize(heat, (W, H))
            overlay = cv2.addWeighted(search_img, 0.45, heat, 0.55, 0)
            overlay_vis = overlay.copy()

            self._draw_box(overlay_vis, gt_box, (0, 255, 0), "GT", 2)
            self._draw_box(overlay_vis, pred_box, (0, 255, 255), "Pred", 2)

            if main_pt is not None:
                self._draw_point(overlay_vis, main_pt, (255, 255, 0), "POS", 5)

            for idx, item in enumerate(neg_boxes):
                self._draw_point(overlay_vis, item["point"], (0, 0, 255), f"NEG{idx}", 4)
                self._draw_box(overlay_vis, item["box"], (0, 0, 255), None, 2)

            cv2.imwrite(os.path.join(save_dir, f"b{batch_idx}_all_in_one_overlay.jpg"), overlay_vis)

            # info txt
            with open(os.path.join(save_dir, f"b{batch_idx}_info.txt"), "w") as f:
                f.write(f"global_step: {self.global_step}\n")
                f.write(f"frame_idx: {frame_idx}\n")
                f.write(f"batch_idx: {batch_idx}\n")
                f.write(f"gt_box_xywh: {gt_box_xywh}\n")
                f.write(f"pred_box_xyxy: {pred_box}\n")
                f.write(f"num_neg_events: {len(neg_events)}\n")
                f.write(f"num_neg_boxes_drawn: {len(neg_boxes)}\n")
                f.write(f"neg_memory_bank_len: {len(neg_memory_bank)}\n")

                try:
                    f.write(f"first_neg_event: {neg_events[0]}\n")
                except Exception:
                    pass

                if 'coords' in peak_dict:
                    try:
                        f.write(f"coords_shape: {tuple(peak_dict['coords'].shape)}\n")
                    except Exception:
                        pass

                if 'scores' in peak_dict:
                    try:
                        scores = peak_dict['scores'][batch_idx].detach().cpu().tolist()
                        f.write(f"peak_scores: {scores}\n")
                    except Exception:
                        pass

        except Exception as e:
            print(f"[DRM_DEBUG] save failed at step {self.global_step}: {e}")
