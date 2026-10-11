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

    def fix_bns(self):
        net = self.net.module if multigpu.is_multi_gpu(self.net) else self.net
        net.box_head.apply(self.fix_bn)

    def fix_bn(self, m):
        classname = m.__class__.__name__
        if classname.find('BatchNorm') != -1:
            m.eval()

    def __call__(self, data):
        out_dict = self.forward_pass(data)
        loss, status = self.compute_losses(out_dict, data)
        return loss, status

    def forward_pass(self, data):
        template_list = []
        search_list = []

        for i in range(self.settings.num_template):
            template_img = data['template_images'][i].view(-1, *data['template_images'].shape[2:])
            template_list.append(template_img)

        for i in range(self.settings.num_search):
            search_img = data['search_images'][i].view(-1, *data['search_images'].shape[2:])
            search_list.append(search_img)

        # IMPORTANT:
        # pass search_anno into model forward so selector branch is computed
        # inside model.forward() instead of inside actor (DDP-safe)
        out_dict = self.net(
            template=template_list,
            search=search_list,
            search_anno=data['search_anno']
        )
        return out_dict

    def _compute_candidate_iou(self, candidate_boxes, gt_bbox_xywh):
        # candidate_boxes: (B, K, 4) cxcywh normalized
        # gt_bbox_xywh: (B, 4)
        B, K, _ = candidate_boxes.shape
        cand_xyxy = box_cxcywh_to_xyxy(candidate_boxes.view(-1, 4)).view(B, K, 4)
        gt_xyxy = box_xywh_to_xyxy(gt_bbox_xywh).clamp(min=0.0, max=1.0).unsqueeze(1).expand(-1, K, -1)

        x1 = torch.maximum(cand_xyxy[..., 0], gt_xyxy[..., 0])
        y1 = torch.maximum(cand_xyxy[..., 1], gt_xyxy[..., 1])
        x2 = torch.minimum(cand_xyxy[..., 2], gt_xyxy[..., 2])
        y2 = torch.minimum(cand_xyxy[..., 3], gt_xyxy[..., 3])

        inter = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)
        area_c = (cand_xyxy[..., 2] - cand_xyxy[..., 0]).clamp(min=0) * \
                 (cand_xyxy[..., 3] - cand_xyxy[..., 1]).clamp(min=0)
        area_g = (gt_xyxy[..., 2] - gt_xyxy[..., 0]).clamp(min=0) * \
                 (gt_xyxy[..., 3] - gt_xyxy[..., 1]).clamp(min=0)
        union = area_c + area_g - inter + 1e-6
        return inter / union

    def compute_losses(self, pred_dict, gt_dict, return_status=True):
        total_status = {}
        device = gt_dict['search_anno'].device
        total_loss = torch.tensor(0., dtype=torch.float, device=device)

        model = self.net.module if multigpu.is_multi_gpu(self.net) else self.net

        gt_gaussian_maps_list = generate_heatmap(
            gt_dict['search_anno'],
            self.cfg.DATA.SEARCH.SIZE,
            self.cfg.MODEL.BACKBONE.STRIDE
        )

        selector_w = self.loss_weight.get('selector', 0.75)

        for i in range(len(pred_dict)):
            loss_dict = {}
            gt_bbox = gt_dict['search_anno'][i]  # (B, 4), xywh normalized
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
                location_loss = self.objective['focal'](pred_dict[i]['score_map'], gt_gaussian_maps)
            else:
                location_loss = torch.tensor(0.0, device=pred_boxes.device)
            loss_dict['focal'] = location_loss

            selector_loss = torch.tensor(0.0, device=pred_boxes.device)
            candidate_best_iou = torch.tensor(0.0, device=pred_boxes.device)
            chosen_iou = torch.tensor(0.0, device=pred_boxes.device)

            if (
                'candidate_boxes' in pred_dict[i]
                and pred_dict[i].get('candidate_selector_scores', None) is not None
                and pred_dict[i].get('candidate_final_scores', None) is not None
            ):
                candidate_boxes = pred_dict[i]['candidate_boxes']
                candidate_base_scores = pred_dict[i]['candidate_base_scores']
                selector_scores = pred_dict[i]['candidate_selector_scores']
                final_scores = pred_dict[i]['candidate_final_scores']

                candidate_ious = self._compute_candidate_iou(candidate_boxes, gt_bbox)

                # soft target is supervision target, do not backprop through it
                with torch.no_grad():
                    soft_target = F.softmax(model.selector_tau * candidate_ious, dim=1)

                selector_log_prob = F.log_softmax(selector_scores, dim=1)
                selector_loss = F.kl_div(selector_log_prob, soft_target, reduction='batchmean')
                loss_dict['selector'] = selector_loss

                # metrics only, no grad
                with torch.no_grad():
                    candidate_ious_det = candidate_ious.detach()
                    final_scores_det = final_scores.detach()

                    best_idx = candidate_ious_det.argmax(dim=1)
                    final_idx = final_scores_det.argmax(dim=1)

                    candidate_best_iou = candidate_ious_det.gather(1, best_idx.unsqueeze(1)).mean()
                    chosen_iou = candidate_ious_det.gather(1, final_idx.unsqueeze(1)).mean()

            loss = (
                loss_dict['giou'] * self.loss_weight.get('giou', 1.0) +
                loss_dict['l1'] * self.loss_weight.get('l1', 1.0) +
                loss_dict['focal'] * self.loss_weight.get('focal', 1.0) +
                selector_loss * selector_w
            )
            total_loss += loss

            if return_status:
                mean_iou = iou.detach().mean()
                total_status.update({
                    f"{i}frame_Loss/total": loss.item(),
                    f"{i}frame_Loss/location": location_loss.item(),
                    f"{i}frame_Loss/selector": selector_loss.item(),
                    f"{i}frame_IoU": mean_iou.item(),
                    f"{i}frame_CandidateBestIoU": candidate_best_iou.item(),
                    f"{i}frame_ChosenCandidateIoU": chosen_iou.item(),
                })

        if return_status:
            return total_loss, total_status
        return total_loss