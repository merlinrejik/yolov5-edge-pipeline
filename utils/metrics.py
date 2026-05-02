import time
import numpy as np


def compute_iou(box1, box2):
    """
    Compute Intersection over Union (IoU)
    box format: [x1, y1, x2, y2]
    """
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)

    box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
    box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])

    union = box1_area + box2_area - intersection

    if union == 0:
        return 0

    return intersection / union


def compute_precision_recall(pred_boxes, gt_boxes, iou_threshold=0.5):
    """
    Compute Precision and Recall
    """
    tp = 0
    fp = 0
    fn = 0

    matched = set()

    for pred in pred_boxes:
        match_found = False
        for i, gt in enumerate(gt_boxes):
            if i in matched:
                continue
            iou = compute_iou(pred, gt)
            if iou >= iou_threshold:
                tp += 1
                matched.add(i)
                match_found = True
                break

        if not match_found:
            fp += 1

    fn = len(gt_boxes) - len(matched)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0

    return precision, recall


def compute_f1_score(precision, recall):
    if precision + recall == 0:
        return 0
    return 2 * (precision * recall) / (precision + recall)


def measure_latency(model, image, runs=10):
    """
    Measure average inference latency
    """
    times = []

    for _ in range(runs):
        start = time.time()
        model(image)
        end = time.time()
        times.append((end - start) * 1000)  # ms

    return np.mean(times), np.std(times)


def summarize_metrics(precision, recall, f1, latency_mean, latency_std):
    print("\n📊 Evaluation Summary")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"F1 Score  : {f1:.4f}")
    print(f"Latency   : {latency_mean:.2f} ms ± {latency_std:.2f}")