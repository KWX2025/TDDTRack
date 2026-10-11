import math
import numpy as np
from lib.models.tddtrack import build_tddtrack
from lib.test.tracker.basetracker import BaseTracker
import torch

from lib.test.tracker.vis_utils import gen_visualization
from lib.test.utils.hann import hann2d
from lib.train.data.processing_utils import sample_target
import cv2
import os

from lib.test.tracker.data_utils import PreprocessorMM
from lib.utils.box_ops import clip_box
from lib.utils.ce_utils import generate_mask_cond


# ================= heatmap utils =================
def normalize_heatmap_vis(heatmap, q=99.5, gamma=0.4):
    """
    heatmap: torch.Tensor or np.ndarray, shape (H,W) or (1,H,W)
    return: np.uint8 (H,W)
    """
    if isinstance(heatmap, torch.Tensor):
        heatmap = heatmap.detach().cpu().float().numpy()

    while heatmap.ndim > 2:
        heatmap = heatmap[0]

    heatmap = np.nan_to_num(heatmap)

    vmax = np.percentile(heatmap, q)
    if vmax <= 1e-8:
        return np.zeros_like(heatmap, dtype=np.uint8)

    heatmap = np.clip(heatmap, 0, vmax) / vmax
    heatmap = heatmap ** gamma
    return (heatmap * 255).astype(np.uint8)


def overlay_heatmap_on_rgb(rgb_img, heatmap_u8, alpha=0.7):
    """
    rgb_img: (H,W,3) RGB
    heatmap_u8: (H,W) uint8
    return: BGR image for cv2.imwrite
    """
    heatmap_color = cv2.applyColorMap(heatmap_u8, cv2.COLORMAP_JET)
    heatmap_color = cv2.resize(
        heatmap_color,
        (rgb_img.shape[1], rgb_img.shape[0]),
        interpolation=cv2.INTER_LINEAR
    )

    if rgb_img.dtype != np.uint8:
        rgb_img = np.clip(rgb_img, 0, 255).astype(np.uint8)

    rgb_bgr = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR)
    return cv2.addWeighted(rgb_bgr, 1 - alpha, heatmap_color, alpha, 0)


class TDDTrack(BaseTracker):
    _sequence_id_counter = 0

    def __init__(self, params):
        super(TDDTrack, self).__init__(params)
        network = build_tddtrack(params.cfg, training=False)

        checkpoint = torch.load(self.params.checkpoint, map_location='cpu', weights_only=False)
        missing_keys, unexpected_keys = network.load_state_dict(checkpoint['net'], strict=False)
        print('Load pretrained model from: ' + self.params.checkpoint)
        print('missing_keys:', missing_keys)
        print('unexpected_keys:', unexpected_keys)

        self.cfg = params.cfg
        self.network = network.cuda()
        self.network.eval()
        self.preprocessor = PreprocessorMM(mean=self.cfg.DATA.MEAN, std=self.cfg.DATA.STD)
        self.state = None
        self.num_template = self.cfg.DATA.TEMPLATE.NUMBER
        self.feat_sz = self.cfg.TEST.SEARCH_SIZE // self.cfg.MODEL.BACKBONE.STRIDE

        self.output_window = hann2d(
            torch.tensor([self.feat_sz, self.feat_sz]).long(),
            centered=True
        ).cuda()
        self.update_intervals = self.cfg.TEST.UPDATE_INTERVALS
        self.update_threshold = self.cfg.TEST.UPDATE_THRESHOLD

        if getattr(params, 'debug', None) is None:
            setattr(params, 'debug', 0)
        self.use_visdom = False
        self.debug = params.debug
        self.frame_id = 0
        if self.debug:
            if not self.use_visdom:
                self.save_dir = "debug"
                if not os.path.exists(self.save_dir):
                    os.makedirs(self.save_dir)
            else:
                self._init_visdom(None, 1)

        self.save_all_boxes = params.save_all_boxes
        self.z_dict1 = {}
        self.sequence_id = TDDTrack._sequence_id_counter
        TDDTrack._sequence_id_counter += 1

        self.pos_memory = None
        self.neg_memory_bank = []
        self.rgb_quality_state = None
        self.tir_quality_state = None

        # ===== heatmap save root（自己改路径）=====
        self.vis_root = "/media/ha/86b55a7b-f57b-7043-88f4-19ec93702db4/xiaorong/score map/best"

        # ===== sequence-related =====
        self.seq_name = None
        self.rgb_gt_dir = None
        self.rgb_heatmap_dir = None

    def initialize(self, image, info: dict):
        # ===== sequence name =====
        if info is None or "sequence_name" not in info or info["sequence_name"] is None:
            raise RuntimeError(
                f"sequence_name not found in info. info keys: {list(info.keys()) if info is not None else None}")

        self.seq_name = str(info["sequence_name"])
        print("[HEATMAP] save folder name =", self.seq_name)

        # ===== create dirs per sequence =====
        self.rgb_gt_dir = os.path.join(self.vis_root, self.seq_name, "rgb_gt")
        self.rgb_heatmap_dir = os.path.join(self.vis_root, self.seq_name, "rgb_heatmap")
        os.makedirs(self.rgb_gt_dir, exist_ok=True)
        os.makedirs(self.rgb_heatmap_dir, exist_ok=True)

        z_patch_arr, resize_factor, z_amask_arr = sample_target(
            image,
            info['init_bbox'],
            self.params.template_factor,
            output_sz=self.params.template_size
        )
        self.z_patch_arr = z_patch_arr

        template = self.preprocessor.process(z_patch_arr)
        with torch.no_grad():
            self.z_dict = [template] * self.num_template

        self.state = info['init_bbox']
        self.frame_id = 0
        self.pos_memory = None
        self.neg_memory_bank = []
        self.rgb_quality_state = None
        self.tir_quality_state = None

        print(f"[OK] Start tracking sequence: {self.seq_name}")

        if self.save_all_boxes:
            all_boxes_save = info['init_bbox'] * self.cfg.MODEL.NUM_OBJECT_QUERIES
            return {"all_boxes": all_boxes_save}

    def track(self, image, info: dict = None):
        H, W, _ = image.shape
        self.frame_id += 1

        x_patch_arr, resize_factor, x_amask_arr = sample_target(
            image,
            self.state,
            self.params.search_factor,
            output_sz=self.params.search_size
        )
        search = self.preprocessor.process(x_patch_arr)

        with torch.no_grad():
            x_dict = [search]
            seq_memory = {
                'pos_memory': self.pos_memory,
                'neg_memory_bank': self.neg_memory_bank,
                'rgb_quality_state': self.rgb_quality_state,
                'tir_quality_state': self.tir_quality_state,
            }
            out_dict = self.network.forward(
                template=self.z_dict,
                search=x_dict,
                sequence_memory=seq_memory
            )

            # 接住模型内部更新后的时序质量状态，供下一帧继续使用
            self.rgb_quality_state = seq_memory.get('rgb_quality_state', None)
            self.tir_quality_state = seq_memory.get('tir_quality_state', None)

        drm_module = self.network.drm_module
        pred_score_map = out_dict[0]['score_map']
        response = self.output_window * pred_score_map

        response_bias_stats = {
            'drm_gate': out_dict[0].get('drm_gate', None),
            'drm_risk_map': out_dict[0].get('drm_risk_map', None),
            'drm_counter_map': out_dict[0].get('drm_counter_map', None),
        }

        pred_boxes = self.network.box_head.cal_bbox(
            response,
            out_dict[0]['size_map'],
            out_dict[0]['offset_map']
        )
        pred_boxes = pred_boxes.view(-1, 4)

        pred_box = (
            pred_boxes.mean(dim=0) * self.params.search_size / resize_factor
        ).tolist()

        self.state = clip_box(self.map_box_back(pred_box, resize_factor), H, W, margin=10)

        if 'memory_feat' in out_dict[0] and 'score_map' in out_dict[0]:
            peak_dict = drm_module.extract_peak_features(response, out_dict[0]['memory_feat'], topk=drm_module.topk)
            main_feat = peak_dict['features'][0, 0]
            main_score = peak_dict['scores'][0, 0]
            pos_seed = out_dict[0].get('pos_memory', None)
            template_seed = out_dict[0].get('template_pos_memory', None)
            if self.pos_memory is None:
                if pos_seed is not None:
                    self.pos_memory = pos_seed[0].detach()
                elif template_seed is not None:
                    self.pos_memory = template_seed[0].detach()
                else:
                    self.pos_memory = main_feat.detach()
            else:
                tmp_seed = template_seed[0] if template_seed is not None else None
                self.pos_memory = drm_module.update_positive_memory(
                    self.pos_memory,
                    main_feat,
                    main_score,
                    template_pos_memory=tmp_seed,
                )

            neg_events = drm_module.select_negative_events(
                peak_dict,
                sample_index=0,
                pos_memory=self.pos_memory,
            )
            if len(neg_events) > 0:
                self.neg_memory_bank = drm_module.update_negative_memory(self.neg_memory_bank, neg_events)
            else:
                self.neg_memory_bank = drm_module.age_negative_memory(self.neg_memory_bank)

        # ===== 保存热力图 =====
        try:
            rgb_search = x_patch_arr[:, :, :3]  # RGBT -> RGB
            heatmap_u8 = normalize_heatmap_vis(response.squeeze(0))
            overlay = overlay_heatmap_on_rgb(rgb_search, heatmap_u8)

            ok = cv2.imwrite(
                os.path.join(self.rgb_heatmap_dir, "%04d.jpg" % self.frame_id),
                overlay
            )
            ############################################################
            save_path = os.path.join(self.rgb_heatmap_dir, "%04d.jpg" % self.frame_id)
            print("[HEATMAP] save_path:", save_path)
            print("[HEATMAP] save_ok:", ok)
            #######################################################################
            # ===== 保存 GT 图 =====
            if ok:
                image_rgb = image[:, :, :3] if image.shape[2] > 3 else image
                rgb_gt_img = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

                # 只画 RGB GT，绿色
                if info is not None and 'rgb_gt_bbox' in info and info['rgb_gt_bbox'] is not None:
                    x1, y1, w, h = info['rgb_gt_bbox']
                    cv2.rectangle(
                        rgb_gt_img,
                        (int(x1), int(y1)),
                        (int(x1 + w), int(y1 + h)),
                        (0, 255, 0),
                        2
                    )

                cv2.imwrite(
                    os.path.join(self.rgb_gt_dir, "%04d.jpg" % self.frame_id),
                    rgb_gt_img
                )
        except Exception as e:
            print(f"[WARN] heatmap save failed at frame {self.frame_id}: {e}")

        conf_score = None
        if self.num_template > 1:
            conf_score, idx = torch.max(response.flatten(1), dim=1, keepdim=True)
            if (self.frame_id % self.update_intervals == 0) and (conf_score > self.update_threshold):
                z_patch_arr, resize_factor, z_amask_arr = sample_target(
                    image,
                    self.state,
                    self.params.template_factor,
                    output_sz=self.params.template_size
                )
                self.z_patch_arr = z_patch_arr
                template = self.preprocessor.process(z_patch_arr)
                self.z_dict.append(template)
                if len(self.z_dict) > self.num_template:
                    self.z_dict.pop(1)

        if self.debug:
            if not self.use_visdom:
                x1, y1, w, h = self.state
                image_BGR = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
                cv2.rectangle(
                    image_BGR,
                    (int(x1), int(y1)),
                    (int(x1 + w), int(y1 + h)),
                    color=(0, 0, 255),
                    thickness=2
                )
                save_path = os.path.join(self.save_dir, "%04d.jpg" % self.frame_id)
                cv2.imwrite(save_path, image_BGR)
            else:
                self.visdom.register((image, info['gt_bbox'].tolist(), self.state), 'Tracking', 1, 'Tracking')
                self.visdom.register(torch.from_numpy(x_patch_arr).permute(2, 0, 1), 'image', 1, 'search_region')
                self.visdom.register(torch.from_numpy(self.z_patch_arr).permute(2, 0, 1), 'image', 1, 'template')
                self.visdom.register(pred_score_map.view(self.feat_sz, self.feat_sz), 'heatmap', 1, 'score_map')
                self.visdom.register(
                    (pred_score_map * self.output_window).view(self.feat_sz, self.feat_sz),
                    'heatmap',
                    1,
                    'score_map_hann'
                )
                if response_bias_stats['drm_risk_map'] is not None:
                    self.visdom.register(response_bias_stats['drm_risk_map'][0, 0], 'heatmap', 1, 'drm_risk_map')

                if 'removed_indexes_s' in out_dict[0] and out_dict[0]['removed_indexes_s']:
                    removed_indexes_s = out_dict[0]['removed_indexes_s']
                    removed_indexes_s = [removed_indexes_s_i.cpu().numpy() for removed_indexes_s_i in removed_indexes_s]
                    masked_search = gen_visualization(x_patch_arr, removed_indexes_s)
                    self.visdom.register(torch.from_numpy(masked_search).permute(2, 0, 1), 'image', 1, 'masked_search')

                while self.pause_mode:
                    if self.step:
                        self.step = False
                        break

        if self.save_all_boxes:
            all_boxes = self.map_box_back_batch(
                pred_boxes * self.params.search_size / resize_factor,
                resize_factor
            )
            all_boxes_save = all_boxes.view(-1).tolist()

            if conf_score is not None:
                return {
                    "target_bbox": self.state,
                    "all_boxes": all_boxes_save,
                    "best_score": conf_score.cpu().numpy()[0][0]
                }
            else:
                return {
                    "target_bbox": self.state,
                    "all_boxes": all_boxes_save,
                    "best_score": None
                }
        else:
            if conf_score is not None:
                return {
                    "target_bbox": self.state,
                    "best_score": conf_score.cpu().numpy()[0][0]
                }
            else:
                return {
                    "target_bbox": self.state,
                    "best_score": None
                }

    def map_box_back(self, pred_box: list, resize_factor: float):
        cx_prev = self.state[0] + 0.5 * self.state[2]
        cy_prev = self.state[1] + 0.5 * self.state[3]
        cx, cy, w, h = pred_box
        half_side = 0.5 * self.params.search_size / resize_factor
        cx_real = cx + (cx_prev - half_side)
        cy_real = cy + (cy_prev - half_side)
        return [cx_real - 0.5 * w, cy_real - 0.5 * h, w, h]

    def map_box_back_batch(self, pred_box: torch.Tensor, resize_factor: float):
        cx_prev = self.state[0] + 0.5 * self.state[2]
        cy_prev = self.state[1] + 0.5 * self.state[3]
        cx, cy, w, h = pred_box.unbind(-1)
        half_side = 0.5 * self.params.search_size / resize_factor
        cx_real = cx + (cx_prev - half_side)
        cy_real = cy + (cy_prev - half_side)
        return torch.stack([cx_real - 0.5 * w, cy_real - 0.5 * h, w, h], dim=-1)

    def add_hook(self):
        conv_features, enc_attn_weights, dec_attn_weights = [], [], []

        for i in range(12):
            self.network.backbone.blocks[i].attn.register_forward_hook(
                lambda self, input, output: enc_attn_weights.append(output[1])
            )

        self.enc_attn_weights = enc_attn_weights


def get_tracker_class():
    return TDDTrack