"""Exploratory dense vessel localization on held-back SEN2MS components.

Only DEN/train can fit the new detector or select its score cutoff. Neither
the exporter’s DEN/val nor USA/train pool is used for those decisions. The
old USA/val result was already known when designing this experiment.
"""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pyarrow.parquet as pq
import torch
from torch import nn
from torch.nn import functional as F

from . import ship_boxes as original
from .detection import vessels
from .metrics import iou, match_boxes


SEED = 2023
THREADS = 5
EPOCHS = 40
STRIDE = 2
THRESHOLDS = tuple(i / 20 for i in range(3, 17))
POOL = {
    ("DEN", "train"): "development",
    ("DEN", "val"): "denmark",
    ("USA", "val"): "previous",
    ("USA", "train"): "usa",
}


def _partition(pools, pairs):
    """Allocate entire overlap components before consulting any labels."""
    groups = {sid: sid for ids in pools.values() for sid in ids}
    for a, b in pairs:
        keep, drop = sorted((groups[a], groups[b]))
        if keep != drop:
            groups = {sid: keep if root == drop else root for sid, root in groups.items()}
    memberships = defaultdict(set)
    for name, ids in pools.items():
        for sid in ids:
            memberships[groups[sid]].add(name)
    # Choose fit vs calibration using only the minimum DEN/train ID in each group.
    dev_ids = defaultdict(list)
    for sid in pools["development"]:
        dev_ids[groups[sid]].append(sid)
    split = {"fit": [], "calibration": [], "denmark": [], "usa": []}
    for ids in dev_ids.values():
        fold = int(sha256(min(ids).encode()).hexdigest(), 16) % 5
        split["calibration" if fold == 0 else "fit"].extend(ids)
    for name in ("denmark", "usa"):
        # Also discard any component shared between the two new evaluation pools.
        split[name] = [sid for sid in pools[name] if memberships[groups[sid]] == {name}]
    return {name: sorted(ids) for name, ids in split.items()}


def _data(offline, development_only=False):
    cache = original.CACHE
    cache.mkdir(parents=True, exist_ok=True)
    for name, digest in original.TABLES.items():
        original._fetch(name, digest, offline)
    hashes = {}
    for filename in ("images.json", "refined_hashes.json"):
        hashes.update(json.loads((original.ROOT / "data/ships" / filename).read_text()))
    pools = {name: [] for name in POOL.values()}
    info = pq.read_table(cache / "images.parquet").to_pylist()
    for row in info:
        key = (row["country"], row["split"])
        if key in POOL:
            pools[POOL[key]].append(row["image_id"])
    ids = sorted(sid for pool in pools.values() for sid in pool)
    if set(ids) != set(hashes) or len(ids) != len(set(hashes.values())):
        raise ValueError("Incomplete or repeated refined image roster")
    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(lambda sid: original._fetch(f"images/{sid}.npy", hashes[sid], offline), ids))
    if len({sha256(original._rgb(sid).tobytes()).digest() for sid in ids}) != len(ids):
        raise ValueError("Repeated RGB input")
    offsets = {}
    pairs = original._overlaps(
        ids, lambda sid: np.load(cache / f"{sid}.npy", allow_pickle=False), offsets,
    )
    split = _partition(pools, pairs)
    # Read references only after assigning components. Do not infer an empty
    # patch from missing annotations without the manifest's explicit flags.
    required = set(pools["development"]) if development_only else hashes.keys()
    boxes = defaultdict(list)
    for row in pq.read_table(cache / "objects.parquet").to_pylist():
        if row["image_id"] not in required:
            continue
        box = [row[key] for key in ("x_min", "y_min", "x_max", "y_max")]
        x1, y1, x2, y2 = box
        if row["class_name"] != "vessel" or not (0 <= x1 < x2 <= 128 and 0 <= y1 < y2 <= 128):
            raise ValueError("Invalid SEN2MS vessel box")
        boxes[row["image_id"]].append(box)
    for row in info:
        sid = row["image_id"]
        if sid in required and (
            row["num_boxes"] != len(boxes[sid]) or row["has_objects"] is not bool(boxes[sid])
            or row["band_order"] != "B04,B03,B02,B08,B11"
        ):
            raise ValueError(f"Image manifest and exported labels disagree for {sid}")
    return pools, split, dict(boxes), pairs, offsets


def _targets(ids, boxes, sigma_cap=4):
    """Gaussian center supervision plus dense, size-normalized box offsets."""
    size = original.SIZE // STRIDE
    array = np.zeros((len(ids), 5, size, size), dtype=np.float32)
    y, x = (np.mgrid[:size, :size] + 0.5) * STRIDE
    for i, sid in enumerate(ids):
        for left, top, right, bottom in boxes[sid]:
            w, h = right - left, bottom - top
            dx, dy = (left + right) / 2 - x, (top + bottom) / 2 - y
            # Retain signal on narrow hulls without letting the largest boxes
            # dominate the regression loss through their pixel count.
            sigma_x = min(sigma_cap, max(w / 5, 1.5))
            sigma_y = min(sigma_cap, max(h / 5, 1.5))
            distance = (dx / sigma_x)**2 + (dy / sigma_y)**2
            heat = np.exp(-0.5 * (distance - distance.min()))
            selected = (heat > array[i, 0]) & (heat >= 0.05)
            array[i, 0, selected] = heat[selected]
            array[i, 1, selected] = dx[selected] / max(w, 4)
            array[i, 2, selected] = dy[selected] / max(h, 4)
            array[i, 3, selected] = np.log(w / 10)
            array[i, 4, selected] = np.log(h / 10)
    return torch.from_numpy(array)


def _block(inputs, outputs, stride=1):
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, padding=1, stride=stride, bias=False),
        nn.BatchNorm2d(outputs), nn.ReLU(inplace=True),
    )


class Pyramid(nn.Module):
    """Fuse fine appearance with context from a deeper stride-eight branch."""

    def __init__(self):
        super().__init__()
        self.fine = _block(3, 12, 2)
        self.middle = nn.Sequential(_block(12, 24, 2), _block(24, 24))
        self.coarse = nn.Sequential(_block(24, 40, 2), _block(40, 40), _block(40, 40))
        self.fuse = _block(64, 24)
        self.head = nn.Sequential(_block(36, 24), nn.Conv2d(24, 5, 1))
        with torch.no_grad():
            self.head[-1].bias[0] = -4

    def forward(self, x):
        fine = self.fine(x)
        middle = self.middle(fine)
        coarse = self.coarse(middle)
        fused = self.fuse(torch.cat([middle, F.interpolate(coarse, scale_factor=2)], dim=1))
        return self.head(torch.cat([fine, F.interpolate(fused, scale_factor=2)], dim=1))


def _fit(ids, boxes, sigma_cap=4):
    images, targets = original._inputs(ids), _targets(ids, boxes, sigma_cap)
    model = Pyramid().to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS, eta_min=0.0001)
    for _ in range(EPOCHS):
        for batch in torch.randperm(len(ids)).split(32):
            x, target = original._augment(images[batch], targets[batch], int(torch.randint(8, (1,))))
            prediction = model(x.contiguous(memory_format=torch.channels_last))
            logits, heat = prediction[:, 0], target[:, 0]
            bce = F.binary_cross_entropy_with_logits(logits, heat, reduction="none")
            focal = (logits.sigmoid() - heat).square() * bce
            error = F.smooth_l1_loss(prediction[:, 1:], target[:, 1:], reduction="none", beta=0.1)
            loss = (focal.sum() + (heat[:, None] * error).sum()) / heat.sum().clamp_min(1)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        scheduler.step()
    return model.eval()


def _decode(output, *, legacy=False):
    """Use the same local maxima and 0.30 NMS for both calibrated detectors."""
    score = output[0].sigmoid()
    maxima = F.max_pool2d(score[None], 3, 1, 1)[0]
    peaks = torch.nonzero((score >= min(THRESHOLDS)) & (score == maxima)).tolist()
    kept = []
    for y, x in sorted(peaks, key=lambda point: -float(score[tuple(point)])):
        width, height = (output[3:5, y, x].clamp(-3, 3).exp() * 10).tolist()
        if legacy:
            # The original regressor predicts offsets in stride-four cells.
            dx, dy = output[1:3, y, x].clamp(-0.5, 0.5).tolist()
            cx = original.STRIDE * (x + 0.5 + dx)
            cy = original.STRIDE * (y + 0.5 + dy)
        else:
            dx, dy = output[1:3, y, x].clamp(-1, 1).tolist()
            cx = STRIDE * (x + 0.5) + dx * max(width, 4)
            cy = STRIDE * (y + 0.5) + dy * max(height, 4)
        box = [max(0, cx - width / 2), max(0, cy - height / 2),
               min(128, cx + width / 2), min(128, cy + height / 2)]
        if box[2] > box[0] and box[3] > box[1] and all(iou(box, prev) <= 0.3 for _, prev in kept):
            kept.append((float(score[y, x]), box))
    return kept


@torch.inference_mode()
def _infer(model, ids, inputs=None):
    """Average the eight symmetries of each square patch after reversing the transforms."""
    outputs = []
    if inputs is None:
        inputs = original._inputs(ids)
    for x in inputs.split(32):
        views = []
        for code in range(8):
            if code & 4:
                batch = x.transpose(2, 3)
            else:
                batch = x
            if code & 2:
                batch = batch.flip(2)
            if code & 1:
                batch = batch.flip(3)
            prediction = model(batch.contiguous(memory_format=torch.channels_last))
            _, aligned = original._augment(batch, prediction, code)
            views.append(aligned)
        outputs.extend(torch.stack(views).mean(dim=0))
    return {sid: _decode(result) for sid, result in zip(ids, outputs)}


@torch.inference_mode()
def _infer_original(model, ids):
    outputs = torch.cat([model(batch) for batch in original._inputs(ids).split(32)])
    return {sid: _decode(output, legacy=True) for sid, output in zip(ids, outputs)}


def _filter(scored, threshold):
    return {sid: [box for score, box in hits if score >= threshold] for sid, hits in scored.items()}


def _calibrate(ids, boxes, predictions):
    """Choose maximum calibration F1 at IoU 0.50, favoring higher thresholds on ties."""
    sweep = []
    for threshold in THRESHOLDS:
        result = original._evaluate(ids, boxes, _filter(predictions, threshold), 0.5)
        sweep.append({"threshold": threshold, "f1": result["f1"]})
    best = max(sweep, key=lambda row: (row["f1"], row["threshold"]))
    return {
        "threshold": best["threshold"], "sweep": sweep,
        "at_050": original._summary(ids, boxes, _filter(predictions, 0.5)),
        "selected": original._summary(ids, boxes, _filter(predictions, best["threshold"])),
    }


def _describe(ids, boxes, pairs):
    return {
        "patches": len(ids), "boxes": sum(len(boxes[sid]) for sid in ids),
        "empty": sum(not boxes[sid] for sid in ids),
        "components": len(original._components(ids, pairs)), "ids": ids,
    }


def _reference_groups(ids, boxes, predictions):
    """Describe recall after full-patch assignment. No coordinates or patch IDs are returned."""
    groups = {k: {"matched": 0, "references": 0} for k in (
        "short_le_6", "short_gt_6", "centered", "off_center", "single", "multiple"
    )}
    for sid in ids:
        truth = boxes[sid]
        matched = {i for i, _, _ in match_boxes(truth, predictions[sid], 0.50)}
        for i, (x1, y1, x2, y2) in enumerate(truth):
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            centered = max(abs(cx - 64), abs(cy - 64)) <= 16
            for key in (
                "short_le_6" if min(x2 - x1, y2 - y1) <= 6 else "short_gt_6",
                "centered" if centered else "off_center",
                "single" if len(truth) == 1 else "multiple",
            ):
                groups[key]["references"] += 1
                groups[key]["matched"] += int(i in matched)
    return groups


def _benchmark(ids, boxes, pairs, offsets, original_model, refined_model, old_threshold, new_threshold):
    """Evaluate frozen methods together, with no fitting on this pool."""
    area = np.ones((128, 128), dtype=bool)
    predictions = {
        "refined": _filter(_infer(refined_model, ids), new_threshold),
        "original": _filter(_infer_original(original_model, ids), old_threshold),
        "baseline": {
            sid: [d["box"] for d in vessels(original._rgb(sid), area, area, "patch")]
            for sid in ids
        },
    }
    representatives = original._components(ids, pairs)
    within = [(a, b) for a, b in pairs if a in ids and b in ids]
    disagreements = sum(
        original._disagreements(boxes[a], boxes[b], *offsets[a, b]) for a, b in within
    )
    return {
        "test": _describe(ids, boxes, pairs),
        "refined_reference_groups": _reference_groups(ids, boxes, predictions["refined"]),
        "reference_pairs_over_nms": sum(
            iou(a, b) > 0.3 for sid in ids for a, b in combinations(boxes[sid], 2)
        ),
        **{name: original._summary(ids, boxes, pred) for name, pred in predictions.items()},
        "dependence": {
            "overlapping_pairs": len(within), "annotation_disagreements": disagreements,
            "test": _describe(representatives, boxes, pairs),
            **{name: original._summary(representatives, boxes, pred) for name, pred in predictions.items()},
        },
    }


def _run(offline):
    pools, split, boxes, pairs, offsets = _data(offline)
    fit, calibration = split["fit"], split["calibration"]
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(SEED)
        refined_model = _fit(fit, {sid: boxes[sid] for sid in fit})
        calibrated = _calibrate(calibration, boxes, _infer(refined_model, calibration))
        # Use identical fitting and calibration examples for both models.
        torch.random.default_generator.manual_seed(original.SEED)
        old_model, _ = original._fit(fit, {sid: boxes[sid] for sid in fit})
        old_calibrated = _calibrate(calibration, boxes, _infer_original(old_model, calibration))
    report = {
        "source": original.SOURCE + "/tree/" + original.REVISION,
        "scope": "Exploratory after seeing USA/val. Prior USA/val excluded from fitting, "
                 "calibration and scoring. Exported single-class vessel labels and explicit "
                 "empty flags have unverified completeness. These are not tanker labels.",
        "protocol": {
            "split": "Detect exact five-band shifted overlaps using nonconstant 8 × 8 windows. "
                     "Group by connected component before using labels. Within DEN/train "
                     "assign SHA256(minimum development ID) mod 5 = 0 to calibration. "
                     "Reserve DEN/val and USA/train components exclusive to each pool. "
                     "Sensitivity uses one lexicographically first ID per component. "
                     "Unknown shared scenes or nearly identical patches may remain.",
            "calibration": "Maximize F1 at IoU 0.50 on DEN/train calibration groups only. "
                           "Resolve ties by higher score threshold. No refit.",
            "comparison": "Same fitting and calibration IDs, separate calibrated thresholds. "
                          "Original uses its historical training recipe and single-view inference. "
                          "The comparison includes changes to supervision and inference. Both models "
                          "use fixed IoU 0.30 NMS, which can suppress neighboring vessels. "
                          "The large-vessel rule runs over whole patches without berth masks.",
        },
        "fit": {
            **_describe(fit, boxes, pairs), "seed": SEED, "epochs": EPOCHS, "stride": STRIDE,
            "threads": THREADS, "torch_version": str(torch.__version__),
            "parameters": sum(p.numel() for p in refined_model.parameters()),
            "architecture": "Stride-2/4/8 fused CNN with Gaussian centers (per-axis sigma "
                            "side/5 bounded to 1.5–4 source pixels), dense normalized "
                            "offsets and log sizes. Focal-weighted BCE plus weighted smooth L1. "
                            "Average logits and regressions over eight square symmetries. NMS IoU 0.30.",
        },
        "calibration": {**_describe(calibration, boxes, pairs), **calibrated},
        "original_train": {
            **_describe(fit, boxes, pairs), "seed": original.SEED, "epochs": original.EPOCHS,
            "stride": original.STRIDE, "threads": THREADS,
        },
        "original_calibration": {**_describe(calibration, boxes, pairs), **old_calibrated},
        "excluded": {
            name: sorted(set(pools[name]) - set(split[name])) for name in ("denmark", "usa")
        },
    }
    for name in ("denmark", "usa"):
        report[name] = _benchmark(
            split[name], boxes, pairs, offsets, old_model, refined_model,
            old_calibrated["threshold"], calibrated["threshold"],
        )
    return report


def _uncapped_development(offline):
    """Descriptive ablation only. Evaluation-pool labels and predictions are excluded."""
    _, split, boxes, pairs, _ = _data(offline, development_only=True)
    fit, calibration = split["fit"], split["calibration"]
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(SEED)
        model = _fit(fit, {sid: boxes[sid] for sid in fit}, sigma_cap=float("inf"))
        scores = _calibrate(calibration, boxes, _infer(model, calibration))
    return {
        "scope": "Uncapped Gaussian ablation on DEN/train only. No test predictions.",
        "fit": _describe(fit, boxes, pairs),
        "calibration": {**_describe(calibration, boxes, pairs), **scores},
    }


def run(offline=False, *, uncapped_development=False):
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(THREADS)
        if uncapped_development:
            return _uncapped_development(offline)
        return _run(offline)
    finally:
        torch.set_num_threads(previous)


def _save(encoded, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", delete=False) as temp:
        temp.write(encoded)
    Path(temp.name).replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="Use cached, pinned patches only")
    parser.add_argument("--save", action="store_true", help="Save outputs/refined/metrics.json")
    parser.add_argument("--uncapped-development", action="store_true",
                        help="Check uncapped targets on DEN/train only, without evaluating test patches")
    args = parser.parse_args()
    result = run(offline=args.offline, uncapped_development=args.uncapped_development)
    encoded = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.save:
        name = "uncapped_development.json" if args.uncapped_development else "metrics.json"
        path = original.ROOT / "outputs/refined" / name
        _save(encoded, path)
        print("Saved", path)
    else:
        print(encoded)


if __name__ == "__main__":
    main()
