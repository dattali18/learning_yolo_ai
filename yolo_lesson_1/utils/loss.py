import torch
import torch.nn as nn


class YOLOLoss(nn.Module):
    def __init__(self, S=7, B=2, C=20):
        super(YOLOLoss, self).__init__()
        self.S = S
        self.B = B
        self.C = C

        self.lambda_coord = 5
        self.lambda_noobj = 0.5

    def compute_iou(self, box1, box2):
        """Compute IoU between two boxes (center format: x, y, w, h)"""
        b1_x1 = box1[..., 0:1] - box1[..., 2:3] / 2
        b1_y1 = box1[..., 1:2] - box1[..., 3:4] / 2
        b1_x2 = box1[..., 0:1] + box1[..., 2:3] / 2
        b1_y2 = box1[..., 1:2] + box1[..., 3:4] / 2

        b2_x1 = box2[..., 0:1] - box2[..., 2:3] / 2
        b2_y1 = box2[..., 1:2] - box2[..., 3:4] / 2
        b2_x2 = box2[..., 0:1] + box2[..., 2:3] / 2
        b2_y2 = box2[..., 1:2] + box2[..., 3:4] / 2

        inter_x1 = torch.max(b1_x1, b2_x1)
        inter_y1 = torch.max(b1_y1, b2_y1)
        inter_x2 = torch.min(b1_x2, b2_x2)
        inter_y2 = torch.min(b1_y2, b2_y2)

        inter_area = torch.clamp(inter_x2 - inter_x1, min=0) * \
                     torch.clamp(inter_y2 - inter_y1, min=0)

        b1_area = (b1_x2 - b1_x1) * (b1_y2 - b1_y1)
        b2_area = (b2_x2 - b2_x1) * (b2_y2 - b2_y1)
        union_area = b1_area + b2_area - inter_area + 1e-6

        return inter_area / union_area

    def forward(self, predictions, target):
        """
        predictions: (batch, S, S, B*5 + C)
        target: (batch, S, S, B*5 + C)
        """
        pred_box1 = predictions[..., :5]
        pred_box2 = predictions[..., 5:10]
        target_box = target[..., :5]

        iou_b1 = self.compute_iou(pred_box1[..., :4], target_box[..., :4])
        iou_b2 = self.compute_iou(pred_box2[..., :4], target_box[..., :4])

        ious = torch.cat([iou_b1.unsqueeze(0), iou_b2.unsqueeze(0)], dim=0)
        _, best_box = torch.max(ious, dim=0)

        exists_box = target[..., 4:5]

        # Box coordinates loss
        box_predictions = exists_box * (
                best_box * pred_box2[..., :4] + (1 - best_box) * pred_box1[..., :4]
        )
        box_targets = exists_box * target_box[..., :4]

        # FIX: Clamp before sqrt, handle w,h separately
        box_predictions[..., 2:4] = torch.sqrt(torch.clamp(torch.abs(box_predictions[..., 2:4]), min=1e-6))
        box_targets[..., 2:4] = torch.sqrt(torch.clamp(box_targets[..., 2:4], min=1e-6))

        box_loss = torch.sum((box_predictions - box_targets) ** 2)

        # Object confidence loss
        pred_conf = best_box * pred_box2[..., 4:5] + (1 - best_box) * pred_box1[..., 4:5]
        object_loss = torch.sum(exists_box * (pred_conf - target_box[..., 4:5]) ** 2)

        # No object confidence loss
        no_object_loss = torch.sum((1 - exists_box) * (pred_box1[..., 4:5]) ** 2)
        no_object_loss += torch.sum((1 - exists_box) * (pred_box2[..., 4:5]) ** 2)

        # Class loss
        class_loss = torch.sum(exists_box * (predictions[..., 10:] - target[..., 10:]) ** 2)

        # Total loss
        loss = (
                self.lambda_coord * box_loss +
                object_loss +
                self.lambda_noobj * no_object_loss +
                class_loss
        )

        return loss