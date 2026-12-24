"""StreamYOLO detection head adapted for IRSTD with NWD loss and NWD-SimOTA."""

from __future__ import annotations

import math
from typing import Literal, Sequence
import torch
import torch.nn as nn
import torch.nn.functional as F

from eval.nwd import HybridNWDIoULoss, NWDLoss
from streamyolo.network_blocks import BaseConv, DWConv, IOUloss, bboxes_iou, bboxes_nwd

RegLossType = Literal["iou", "nwd", "hybrid_nwd_iou"]


class IRSTDStreamHead(nn.Module):
    """YOLOX/StreamYOLO decoupled head with configurable IoU / NWD / Hybrid loss and SimOTA."""

    def __init__(
        self,
        num_classes: int = 1,
        width: float = 0.5,
        strides: Sequence[int] = (8, 16, 32),
        in_channels: Sequence[int] = (256, 512, 1024),
        act: str = "silu",
        depthwise: bool = False,
        loss_type: RegLossType = "nwd",
        nwd_c: float = 6.0,
        nwd_weight: float = 0.7,
        use_nwd_in_simota: bool = True,
    ) -> None:
        super().__init__()
        self.n_anchors = 1
        self.num_classes = int(num_classes)
        self.decode_in_inference = True
        self.loss_type = loss_type
        self.nwd_c = float(nwd_c)
        self.nwd_weight = float(nwd_weight)
        self.use_nwd_in_simota = bool(use_nwd_in_simota)

        self.cls_convs = nn.ModuleList()
        self.reg_convs = nn.ModuleList()
        self.cls_preds = nn.ModuleList()
        self.reg_preds = nn.ModuleList()
        self.obj_preds = nn.ModuleList()
        self.stems = nn.ModuleList()
        Conv = DWConv if depthwise else BaseConv

        mid_ch = int(256 * width)
        for ch in in_channels:
            self.stems.append(BaseConv(int(ch * width), mid_ch, ksize=1, stride=1, act=act))
            self.cls_convs.append(
                nn.Sequential(
                    Conv(mid_ch, mid_ch, ksize=3, stride=1, act=act),
                    Conv(mid_ch, mid_ch, ksize=3, stride=1, act=act),
                )
            )
            self.reg_convs.append(
                nn.Sequential(
                    Conv(mid_ch, mid_ch, ksize=3, stride=1, act=act),
                    Conv(mid_ch, mid_ch, ksize=3, stride=1, act=act),
                )
            )
            self.cls_preds.append(nn.Conv2d(mid_ch, self.n_anchors * self.num_classes, 1, 1, 0))
            self.reg_preds.append(nn.Conv2d(mid_ch, 4, 1, 1, 0))
            self.obj_preds.append(nn.Conv2d(mid_ch, self.n_anchors, 1, 1, 0))

        self.use_l1 = False
        self.l1_loss = nn.L1Loss(reduction="none")
        self.bcewithlog_loss = nn.BCEWithLogitsLoss(reduction="none")
        if loss_type == "iou":
            self.reg_loss_fn: nn.Module = IOUloss(reduction="none", loss_type="iou")
        elif loss_type == "nwd":
            self.reg_loss_fn = NWDLoss(C=self.nwd_c, box_format="cxcywh", reduction="none")
        elif loss_type == "hybrid_nwd_iou":
            self.reg_loss_fn = HybridNWDIoULoss(
                nwd_weight=self.nwd_weight,
                C=self.nwd_c,
                box_format="cxcywh",
                reduction="none",
            )
        else:
            raise ValueError(f"Unsupported loss_type: {loss_type}")

        self.strides = list(strides)
        self.grids: list[torch.Tensor] = [torch.zeros(1)] * len(in_channels)
        self.hw: list[tuple[int, int]] = []
        self.initialize_biases(1e-2)

    def initialize_biases(self, prior_prob: float) -> None:
        bias_val = -math.log((1.0 - prior_prob) / prior_prob)
        for conv in self.cls_preds:
            b = conv.bias.view(self.n_anchors, -1)
            b.data.fill_(bias_val)
            conv.bias = nn.Parameter(b.view(-1), requires_grad=True)
        for conv in self.obj_preds:
            b = conv.bias.view(self.n_anchors, -1)
            b.data.fill_(bias_val)
            conv.bias = nn.Parameter(b.view(-1), requires_grad=True)

    def forward(
        self,
        xin: Sequence[torch.Tensor],
        labels: torch.Tensor | None = None,
        imgs: torch.Tensor | None = None,
    ):
        outputs = []
        origin_preds = []
        x_shifts = []
        y_shifts = []
        expanded_strides = []

        for k, (cls_conv, reg_conv, stride_this_level, x) in enumerate(
            zip(self.cls_convs, self.reg_convs, self.strides, xin)
        ):
            x = self.stems[k](x)
            cls_feat = cls_conv(x)
            cls_output = self.cls_preds[k](cls_feat)

            reg_feat = reg_conv(x)
            reg_output = self.reg_preds[k](reg_feat)
            obj_output = self.obj_preds[k](reg_feat)

            if self.training and labels is not None:
                output = torch.cat([reg_output, obj_output, cls_output], dim=1)
                output, grid = self.get_output_and_grid(output, k, stride_this_level)
                x_shifts.append(grid[:, :, 0])
                y_shifts.append(grid[:, :, 1])
                expanded_strides.append(
                    torch.full((1, grid.shape[1]), float(stride_this_level), dtype=x.dtype, device=x.device)
                )
                if self.use_l1:
                    bs = reg_output.shape[0]
                    hsize, wsize = reg_output.shape[-2:]
                    orig = (
                        reg_output.view(bs, self.n_anchors, 4, hsize, wsize)
                        .permute(0, 1, 3, 4, 2)
                        .reshape(bs, -1, 4)
                    )
                    origin_preds.append(orig.clone())
            else:
                output = torch.cat([reg_output, obj_output.sigmoid(), cls_output.sigmoid()], dim=1)

            outputs.append(output)

        if self.training and labels is not None:
            return self.get_losses(
                x_shifts=x_shifts,
                y_shifts=y_shifts,
                expanded_strides=expanded_strides,
                labels=labels,
                outputs=torch.cat(outputs, dim=1),
                origin_preds=origin_preds,
                dtype=xin[0].dtype,
            )

        self.hw = [(int(x.shape[-2]), int(x.shape[-1])) for x in outputs]
        cat_out = torch.cat([x.flatten(start_dim=2) for x in outputs], dim=2).permute(0, 2, 1)
        if self.decode_in_inference:
            return self.decode_outputs(cat_out)
        return cat_out

    def get_output_and_grid(
        self,
        output: torch.Tensor,
        k: int,
        stride: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        grid = self.grids[k]
        batch_size = output.shape[0]
        n_ch = 5 + self.num_classes
        hsize, wsize = output.shape[-2:]
        if grid.shape[2:4] != output.shape[2:4] or grid.device != output.device or grid.dtype != output.dtype:
            yv, xv = torch.meshgrid(
                torch.arange(hsize, device=output.device),
                torch.arange(wsize, device=output.device),
                indexing="ij",
            )
            grid = torch.stack((xv, yv), dim=2).view(1, 1, hsize, wsize, 2).to(dtype=output.dtype)
            self.grids[k] = grid

        output = (
            output.view(batch_size, self.n_anchors, n_ch, hsize, wsize)
            .permute(0, 1, 3, 4, 2)
            .reshape(batch_size, self.n_anchors * hsize * wsize, -1)
        )
        grid_flat = grid.view(1, -1, 2)
        reg_xy = (output[..., :2] + grid_flat) * stride
        reg_wh = torch.exp(output[..., 2:4].clamp(min=-10.0, max=10.0)) * stride
        decoded = torch.cat([reg_xy, reg_wh, output[..., 4:]], dim=-1)
        return decoded, grid_flat

    def decode_outputs(self, outputs: torch.Tensor) -> torch.Tensor:
        grids = []
        strides = []
        for (hsize, wsize), stride in zip(self.hw, self.strides):
            yv, xv = torch.meshgrid(
                torch.arange(hsize, device=outputs.device),
                torch.arange(wsize, device=outputs.device),
                indexing="ij",
            )
            grid = torch.stack((xv, yv), dim=2).view(1, -1, 2)
            grids.append(grid)
            strides.append(torch.full((*grid.shape[:2], 1), float(stride), device=outputs.device))

        grids_t = torch.cat(grids, dim=1).to(dtype=outputs.dtype)
        strides_t = torch.cat(strides, dim=1).to(dtype=outputs.dtype)
        xy = (outputs[..., :2] + grids_t) * strides_t
        wh = torch.exp(outputs[..., 2:4].clamp(min=-10.0, max=10.0)) * strides_t
        return torch.cat([xy, wh, outputs[..., 4:]], dim=-1)

    def get_losses(
        self,
        x_shifts: list[torch.Tensor],
        y_shifts: list[torch.Tensor],
        expanded_strides: list[torch.Tensor],
        labels: torch.Tensor,
        outputs: torch.Tensor,
        origin_preds: list[torch.Tensor],
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]:
        bbox_preds = outputs[:, :, :4]
        obj_preds = outputs[:, :, 4:5]
        cls_preds = outputs[:, :, 5:]

        label_cut = labels[..., :5]
        # Valid labels have positive box width & height (columns 3 and 4).
        nlabel = ((label_cut[:, :, 3] > 0) & (label_cut[:, :, 4] > 0)).sum(dim=1)

        total_num_anchors = outputs.shape[1]
        x_shifts_cat = torch.cat(x_shifts, dim=1)
        y_shifts_cat = torch.cat(y_shifts, dim=1)
        expanded_strides_cat = torch.cat(expanded_strides, dim=1)
        origin_preds_cat = torch.cat(origin_preds, dim=1) if self.use_l1 else None

        cls_targets = []
        reg_targets = []
        l1_targets = []
        obj_targets = []
        fg_masks = []

        num_fg = 0.0
        num_gts = 0.0
        nlabel_list = nlabel.tolist()

        for batch_idx in range(outputs.shape[0]):
            num_gt = int(nlabel_list[batch_idx])
            num_gts += num_gt
            if num_gt == 0:
                cls_target = outputs.new_zeros((0, self.num_classes))
                reg_target = outputs.new_zeros((0, 4))
                l1_target = outputs.new_zeros((0, 4))
                obj_target = outputs.new_zeros((total_num_anchors, 1))
                fg_mask = outputs.new_zeros(total_num_anchors, dtype=torch.bool)
            else:
                gt_bboxes_per_image = label_cut[batch_idx, :num_gt, 1:5]
                gt_classes = label_cut[batch_idx, :num_gt, 0]
                bboxes_preds_per_image = bbox_preds[batch_idx]

                (
                    gt_matched_classes,
                    fg_mask,
                    pred_sim_this_matching,
                    matched_gt_inds,
                    num_fg_img,
                ) = self.get_assignments(
                    batch_idx=batch_idx,
                    num_gt=num_gt,
                    total_num_anchors=total_num_anchors,
                    gt_bboxes_per_image=gt_bboxes_per_image,
                    gt_classes=gt_classes,
                    bboxes_preds_per_image=bboxes_preds_per_image,
                    expanded_strides=expanded_strides_cat,
                    x_shifts=x_shifts_cat,
                    y_shifts=y_shifts_cat,
                    cls_preds=cls_preds,
                    obj_preds=obj_preds,
                )

                num_fg += num_fg_img
                cls_target = (
                    F.one_hot(gt_matched_classes.to(torch.int64), self.num_classes).to(dtype)
                    * pred_sim_this_matching.to(dtype).unsqueeze(-1)
                )
                obj_target = fg_mask.unsqueeze(-1).to(dtype)
                reg_target = gt_bboxes_per_image[matched_gt_inds].to(dtype)
                if self.use_l1:
                    l1_target = self.get_l1_target(
                        outputs.new_zeros((num_fg_img, 4)),
                        gt_bboxes_per_image[matched_gt_inds],
                        expanded_strides_cat[0][fg_mask],
                        x_shifts=x_shifts_cat[0][fg_mask],
                        y_shifts=y_shifts_cat[0][fg_mask],
                    )
                else:
                    l1_target = outputs.new_zeros((0, 4))

            cls_targets.append(cls_target)
            reg_targets.append(reg_target)
            obj_targets.append(obj_target.to(dtype))
            fg_masks.append(fg_mask)
            if self.use_l1:
                l1_targets.append(l1_target)

        cls_targets_cat = torch.cat(cls_targets, dim=0)
        reg_targets_cat = torch.cat(reg_targets, dim=0)
        obj_targets_cat = torch.cat(obj_targets, dim=0)
        fg_masks_cat = torch.cat(fg_masks, dim=0)

        num_fg_denom = max(num_fg, 1.0)
        if fg_masks_cat.any():
            loss_reg = self.reg_loss_fn(bbox_preds.view(-1, 4)[fg_masks_cat], reg_targets_cat).sum() / num_fg_denom
            loss_cls = (
                self.bcewithlog_loss(cls_preds.view(-1, self.num_classes)[fg_masks_cat], cls_targets_cat).sum()
                / num_fg_denom
            )
        else:
            loss_reg = bbox_preds.sum() * 0.0
            loss_cls = cls_preds.sum() * 0.0

        loss_obj = self.bcewithlog_loss(obj_preds.view(-1, 1), obj_targets_cat).sum() / num_fg_denom

        if self.use_l1 and origin_preds_cat is not None and fg_masks_cat.any():
            l1_targets_cat = torch.cat(l1_targets, dim=0)
            loss_l1 = self.l1_loss(origin_preds_cat.view(-1, 4)[fg_masks_cat], l1_targets_cat).sum() / num_fg_denom
        else:
            loss_l1 = outputs.new_tensor(0.0)

        reg_weight = 5.0
        total_loss = reg_weight * loss_reg + loss_obj + loss_cls + loss_l1
        return (
            total_loss,
            reg_weight * loss_reg,
            loss_obj,
            loss_cls,
            loss_l1,
            float(num_fg / max(num_gts, 1.0)),
        )

    @staticmethod
    def get_l1_target(
        l1_target: torch.Tensor,
        gt: torch.Tensor,
        stride: torch.Tensor,
        x_shifts: torch.Tensor,
        y_shifts: torch.Tensor,
        eps: float = 1e-8,
    ) -> torch.Tensor:
        l1_target[:, 0] = gt[:, 0] / stride - x_shifts
        l1_target[:, 1] = gt[:, 1] / stride - y_shifts
        l1_target[:, 2] = torch.log(gt[:, 2] / stride + eps)
        l1_target[:, 3] = torch.log(gt[:, 3] / stride + eps)
        return l1_target

    @torch.no_grad()
    def get_assignments(
        self,
        batch_idx: int,
        num_gt: int,
        total_num_anchors: int,
        gt_bboxes_per_image: torch.Tensor,
        gt_classes: torch.Tensor,
        bboxes_preds_per_image: torch.Tensor,
        expanded_strides: torch.Tensor,
        x_shifts: torch.Tensor,
        y_shifts: torch.Tensor,
        cls_preds: torch.Tensor,
        obj_preds: torch.Tensor,
    ):
        fg_mask, is_in_boxes_and_center = self.get_in_boxes_info(
            gt_bboxes_per_image=gt_bboxes_per_image,
            expanded_strides=expanded_strides,
            x_shifts=x_shifts,
            y_shifts=y_shifts,
            total_num_anchors=total_num_anchors,
            num_gt=num_gt,
        )

        bboxes_preds_fg = bboxes_preds_per_image[fg_mask]
        cls_preds_fg = cls_preds[batch_idx][fg_mask]
        obj_preds_fg = obj_preds[batch_idx][fg_mask]
        num_in_boxes_anchor = bboxes_preds_fg.shape[0]

        if self.use_nwd_in_simota:
            pair_wise_nwd = bboxes_nwd(gt_bboxes_per_image, bboxes_preds_fg, C=self.nwd_c, xyxy=False)
            if self.loss_type == "hybrid_nwd_iou":
                pair_wise_iou = bboxes_iou(gt_bboxes_per_image, bboxes_preds_fg, xyxy=False)
                pair_wise_sim = self.nwd_weight * pair_wise_nwd + (1.0 - self.nwd_weight) * pair_wise_iou
            else:
                pair_wise_sim = pair_wise_nwd
        else:
            pair_wise_sim = bboxes_iou(gt_bboxes_per_image, bboxes_preds_fg, xyxy=False)

        pair_wise_sim_loss = -torch.log(pair_wise_sim.clamp(min=1e-8))

        gt_cls_per_image = (
            F.one_hot(gt_classes.to(torch.int64), self.num_classes)
            .float()
            .unsqueeze(1)
            .repeat(1, num_in_boxes_anchor, 1)
        )

        device_type = "cuda" if cls_preds_fg.is_cuda else "cpu"
        with torch.amp.autocast(device_type=device_type, enabled=False):
            cls_probs = (
                cls_preds_fg.float().unsqueeze(0).repeat(num_gt, 1, 1).sigmoid()
                * obj_preds_fg.float().unsqueeze(0).repeat(num_gt, 1, 1).sigmoid()
            )
            pair_wise_cls_loss = F.binary_cross_entropy(
                cls_probs.clamp(min=1e-7, max=1.0 - 1e-7).sqrt(),
                gt_cls_per_image,
                reduction="none",
            ).sum(-1)

        cost = (
            pair_wise_cls_loss
            + 3.0 * pair_wise_sim_loss
            + 100000.0 * (~is_in_boxes_and_center)
        )

        num_fg, gt_matched_classes, pred_sim_this_matching, matched_gt_inds = self.dynamic_k_matching(
            cost=cost,
            pair_wise_sim=pair_wise_sim,
            gt_classes=gt_classes,
            num_gt=num_gt,
            fg_mask=fg_mask,
        )
        return gt_matched_classes, fg_mask, pred_sim_this_matching, matched_gt_inds, num_fg

    def get_in_boxes_info(
        self,
        gt_bboxes_per_image: torch.Tensor,
        expanded_strides: torch.Tensor,
        x_shifts: torch.Tensor,
        y_shifts: torch.Tensor,
        total_num_anchors: int,
        num_gt: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        expanded_strides_img = expanded_strides[0]
        x_centers = ((x_shifts[0] + 0.5) * expanded_strides_img).unsqueeze(0)
        y_centers = ((y_shifts[0] + 0.5) * expanded_strides_img).unsqueeze(0)

        half_w = 0.5 * gt_bboxes_per_image[:, 2:3]
        half_h = 0.5 * gt_bboxes_per_image[:, 3:4]
        gt_l = gt_bboxes_per_image[:, 0:1] - half_w
        gt_r = gt_bboxes_per_image[:, 0:1] + half_w
        gt_t = gt_bboxes_per_image[:, 1:2] - half_h
        gt_b = gt_bboxes_per_image[:, 1:2] + half_h

        is_in_boxes = (x_centers > gt_l) & (y_centers > gt_t) & (gt_r > x_centers) & (gt_b > y_centers)
        is_in_boxes_all = is_in_boxes.any(dim=0)

        center_radius = 2.5
        rad = (center_radius * expanded_strides_img).unsqueeze(0)
        c_l = gt_bboxes_per_image[:, 0:1] - rad
        c_r = gt_bboxes_per_image[:, 0:1] + rad
        c_t = gt_bboxes_per_image[:, 1:2] - rad
        c_b = gt_bboxes_per_image[:, 1:2] + rad
        is_in_centers = (x_centers > c_l) & (y_centers > c_t) & (c_r > x_centers) & (c_b > y_centers)
        is_in_centers_all = is_in_centers.any(dim=0)

        is_in_boxes_anchor = is_in_boxes_all | is_in_centers_all
        in_box_sel = is_in_boxes[:, is_in_boxes_anchor]
        in_ctr_sel = is_in_centers[:, is_in_boxes_anchor]
        is_in_boxes_and_center = in_box_sel & in_ctr_sel

        # For tiny 1-8 px targets whose box contains zero stride-8 grid centers,
        # fall back to center-radius anchors when NWD-SimOTA is active (branchless, no CUDA sync).
        if self.use_nwd_in_simota:
            empty_gt = ~is_in_boxes_and_center.any(dim=1, keepdim=True)
            is_in_boxes_and_center = torch.where(empty_gt, in_ctr_sel, is_in_boxes_and_center)

        return is_in_boxes_anchor, is_in_boxes_and_center

    @staticmethod
    def dynamic_k_matching(
        cost: torch.Tensor,
        pair_wise_sim: torch.Tensor,
        gt_classes: torch.Tensor,
        num_gt: int,
        fg_mask: torch.Tensor,
    ) -> tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]:
        n_candidate_k = min(10, pair_wise_sim.size(1))
        topk_sims, _ = torch.topk(pair_wise_sim, n_candidate_k, dim=1)
        dynamic_ks = torch.clamp(topk_sims.sum(dim=1).int(), min=1, max=cost.size(1))

        # Fast path for single-target IRSTD frames (eliminates conflict matrix & extra CUDA syncs)
        if num_gt == 1:
            k = int(dynamic_ks[0].item())
            pos_idx = torch.topk(cost[0], k=k, largest=False).indices.sort().values
            fg_indices = fg_mask.nonzero(as_tuple=False).squeeze(1)
            fg_mask.zero_()
            fg_mask[fg_indices[pos_idx]] = True
            matched_gt_inds = torch.zeros(k, dtype=torch.long, device=cost.device)
            gt_matched_classes = gt_classes.expand(k)
            pred_sim_this_matching = pair_wise_sim[0, pos_idx]
            return k, gt_matched_classes, pred_sim_this_matching, matched_gt_inds

        matching_matrix = torch.zeros_like(cost)
        dynamic_ks_list = dynamic_ks.tolist()
        for gt_idx in range(num_gt):
            k = int(dynamic_ks_list[gt_idx])
            _, pos_idx = torch.topk(cost[gt_idx], k=k, largest=False)
            matching_matrix[gt_idx, pos_idx] = 1.0

        anchor_matching_gt = matching_matrix.sum(dim=0)
        if (anchor_matching_gt > 1).any():
            _, cost_argmin = torch.min(cost[:, anchor_matching_gt > 1], dim=0)
            matching_matrix[:, anchor_matching_gt > 1] = 0.0
            matching_matrix[cost_argmin, anchor_matching_gt > 1] = 1.0

        fg_mask_inboxes = matching_matrix.sum(dim=0) > 0.0
        num_fg = int(fg_mask_inboxes.sum().item())
        fg_mask[fg_mask.clone()] = fg_mask_inboxes

        matched_gt_inds = matching_matrix[:, fg_mask_inboxes].argmax(dim=0)
        gt_matched_classes = gt_classes[matched_gt_inds]
        pred_sim_this_matching = (matching_matrix * pair_wise_sim).sum(dim=0)[fg_mask_inboxes]
        return num_fg, gt_matched_classes, pred_sim_this_matching, matched_gt_inds
