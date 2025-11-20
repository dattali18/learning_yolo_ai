import torch


def non_max_suppression(boxes, scores, iou_threshold=0.5):
    """
    Args:
        boxes: (N, 4) - [x1, y1, x2, y2]
        scores: (N,)
        iou_threshold: IoU threshold for suppression
    Returns:
        keep: indices to keep
    """
    if len(boxes) == 0:
        return []

    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]

    areas = (x2 - x1) * (y2 - y1)
    _, order = scores.sort(descending=True)

    keep = []
    while len(order) > 0:
        i = order[0]
        keep.append(i.item())

        if len(order) == 1:
            break

        # IoU with remaining boxes
        xx1 = torch.max(x1[i], x1[order[1:]])
        yy1 = torch.max(y1[i], y1[order[1:]])
        xx2 = torch.min(x2[i], x2[order[1:]])
        yy2 = torch.min(y2[i], y2[order[1:]])

        w = torch.clamp(xx2 - xx1, min=0)
        h = torch.clamp(yy2 - yy1, min=0)
        inter = w * h

        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)

        # Keep boxes with IoU < threshold
        mask = iou <= iou_threshold
        order = order[1:][mask]

    return keep


def decode_predictions(predictions, S=7, B=2, C=20, conf_threshold=0.5, iou_threshold=0.5):
    """
    Convert YOLO output to bounding boxes
    Args:
        predictions: (batch, S, S, B*5 + C)
    Returns:
        List of detections per image: [(boxes, scores, classes), ...]
        boxes: (N, 4) - [x1, y1, x2, y2] normalized to [0, 1]
    """
    batch_size = predictions.shape[0]
    results = []

    for b in range(batch_size):
        pred = predictions[b]  # (S, S, B*5 + C)

        all_boxes = []
        all_scores = []
        all_classes = []

        for i in range(S):
            for j in range(S):
                # Get class probabilities
                class_probs = pred[i, j, B * 5:]  # (C,)

                # Check both boxes
                for box_idx in range(B):
                    box_data = pred[i, j, box_idx * 5:(box_idx + 1) * 5]
                    x_cell, y_cell, w, h, confidence = box_data

                    # Convert to absolute coordinates
                    x_center = (j + x_cell) / S
                    y_center = (i + y_cell) / S

                    # Get class scores
                    class_scores = confidence * class_probs
                    max_score, class_idx = torch.max(class_scores, dim=0)

                    if max_score > conf_threshold:
                        # Convert to corner format
                        x1 = x_center - w / 2
                        y1 = y_center - h / 2
                        x2 = x_center + w / 2
                        y2 = y_center + h / 2

                        all_boxes.append([x1, y1, x2, y2])
                        all_scores.append(max_score)
                        all_classes.append(class_idx)

        if len(all_boxes) > 0:
            boxes = torch.stack([torch.tensor(b) for b in all_boxes])
            scores = torch.stack(all_scores)
            classes = torch.stack(all_classes)

            # Apply NMS per class
            keep_indices = []
            for c in torch.unique(classes):
                mask = classes == c
                class_boxes = boxes[mask]
                class_scores = scores[mask]
                class_indices = torch.where(mask)[0]

                keep = non_max_suppression(class_boxes, class_scores, iou_threshold)
                keep_indices.extend(class_indices[keep].tolist())

            boxes = boxes[keep_indices]
            scores = scores[keep_indices]
            classes = classes[keep_indices]
        else:
            boxes = torch.empty((0, 4))
            scores = torch.empty(0)
            classes = torch.empty(0, dtype=torch.long)

        results.append((boxes, scores, classes))

    return results