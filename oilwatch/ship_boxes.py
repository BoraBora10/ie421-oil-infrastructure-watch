"""Independent, supervised 10 m Sentinel-2 ship-box benchmark on SEN2MS patches.

Train from scratch on DEN/train and score all USA/val patches. No Rotterdam
data, berth masks, pre-trained weights or test-time fitting enter this exercise.
"""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import pyarrow.parquet as pq
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import torch
from torch import nn
from torch.nn import functional as F

from .detection import vessels
from .metrics import iou, match_boxes


ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data/cache/ships"
SOURCE = "https://huggingface.co/datasets/jfloresf/sen2ms-optical"
REVISION = "878772d858d31d6a491d1ecf459b821b68377351"
TABLES = {
    "images.parquet": "e0c11729036d096dcce504b7fe7f5800e597d45a3c115277feca9e5c55cbf64f",
    "objects.parquet": "a4509c8bc13eceedc9b9dc0ac6bfc88829437fd28e229ad2aa2e0a2a43efce89",
}
SEED = 421
EPOCHS = 32
STRIDE = 4
SIZE = 128
SCORE = 0.5


def _fetch(name, digest, offline):
    """Verify immutable data before use. No archive extraction or model files."""
    target = CACHE / Path(name).name
    if target.exists():
        if sha256(target.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Corrupt cached SEN2MS file: {target.name}")
        return
    if offline:
        raise FileNotFoundError(f"Missing {target.name}. Run the ship benchmark once online.")
    retry = Retry(total=3, backoff_factor=1, status_forcelist=(429, 500, 502, 503, 504))
    with requests.Session() as session:
        session.mount("https://", HTTPAdapter(max_retries=retry))
        response = session.get(f"{SOURCE}/resolve/{REVISION}/{name}", timeout=30)
        response.raise_for_status()
        if sha256(response.content).hexdigest() != digest:
            raise ValueError(f"Unexpected SEN2MS digest: {name}")
        with NamedTemporaryFile(dir=CACHE, delete=False) as tmp:
            tmp.write(response.content)
        Path(tmp.name).replace(target)


def _split(info, annotations, hashes):
    """Require an explicit image record, matching object count and presence flag."""
    train = sorted(r["image_id"] for r in info if r["country"] == "DEN" and r["split"] == "train")
    test = sorted(r["image_id"] for r in info if r["country"] == "USA" and r["split"] == "val")
    if set(train + test) != set(hashes) or len(train + test) != len(set(hashes.values())):
        raise ValueError("Incomplete SEN2MS split or duplicate image content")
    boxes = defaultdict(list)
    for row in annotations:
        if row["image_id"] in hashes:
            box = [row[key] for key in ("x_min", "y_min", "x_max", "y_max")]
            x1, y1, x2, y2 = box
            if row["class_name"] != "vessel" or not (0 <= x1 < x2 <= SIZE and 0 <= y1 < y2 <= SIZE):
                raise ValueError(f"Invalid vessel annotation in {row['image_id']}")
            boxes[row["image_id"]].append(box)
    for row in info:
        sid = row["image_id"]
        if sid in hashes and (
            len(boxes[sid]) != row["num_boxes"] or row["has_objects"] is not bool(boxes[sid])
            or row["band_order"] != "B04,B03,B02,B08,B11"
        ):
            raise ValueError(f"Invalid labels or band order for {sid}")
    return train, test, dict(boxes)


def _dataset(offline):
    CACHE.mkdir(parents=True, exist_ok=True)
    for name, digest in TABLES.items():
        _fetch(name, digest, offline)
    hashes = json.loads((ROOT / "data/ships/images.json").read_text())
    info = pq.read_table(CACHE / "images.parquet").to_pylist()
    annotations = pq.read_table(CACHE / "objects.parquet").to_pylist()
    train, test, boxes = _split(info, annotations, hashes)
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(lambda sid: _fetch(f"images/{sid}.npy", hashes[sid], offline), train + test))
    # A change in the two unused bands could hide duplicate RGB content.
    if len({sha256(_rgb(sid).tobytes()).digest() for sid in train + test}) != len(hashes):
        raise ValueError("Duplicate RGB content in the selected patches")
    return train, test, boxes


def _rgb(sid):
    data = np.load(CACHE / f"{sid}.npy", allow_pickle=False)
    if data.shape != (SIZE, SIZE, 5) or not np.isfinite(data).all():
        raise ValueError(f"Invalid SEN2MS image: {sid}")
    return np.clip(data[:, :, :3], 0, 255).astype(np.uint8)


def _inputs(ids):
    rgb = np.stack([_rgb(sid) for sid in ids])
    return torch.from_numpy(rgb).permute(0, 3, 1, 2).float().div_(255).sqrt_()


def _targets(ids, boxes):
    """One center per stride-four cell. Prefer the larger box on a training collision."""
    grid = SIZE // STRIDE
    targets = np.zeros((len(ids), 5, grid, grid), np.float32)
    for i, sid in enumerate(ids):
        ordered = sorted(boxes[sid], key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
        for left, top, right, bottom in ordered:
            x, y = (left + right) / (2 * STRIDE), (top + bottom) / (2 * STRIDE)
            targets[i, :, int(y), int(x)] = [
                1, x - int(x) - 0.5, y - int(y) - 0.5,
                np.log((right - left) / 10), np.log((bottom - top) / 10),
            ]
    return torch.from_numpy(targets)


def _augment(images, targets, code):
    """Flip or transpose both the images and the corresponding center/size targets."""
    if code & 1:
        images = images.flip(3)
        targets = targets.flip(3)
        targets[:, 1].neg_()
    if code & 2:
        images = images.flip(2)
        targets = targets.flip(2)
        targets[:, 2].neg_()
    if code & 4:
        images = images.transpose(2, 3)
        targets = targets[:, [0, 2, 1, 4, 3]].transpose(2, 3)
    return images, targets


def _network():
    layers = []
    source = 3
    for i, channels in enumerate([16, 32, 48, 48, 48, 48]):
        layers.extend([
            nn.Conv2d(source, channels, 3, stride=2 if i < 2 else 1, padding=1, bias=False),
            nn.BatchNorm2d(channels), nn.ReLU(inplace=True),
        ])
        source = channels
    head = nn.Conv2d(source, 5, 1)
    with torch.no_grad():
        head.bias[0] = -4
    return nn.Sequential(*layers, head).to(memory_format=torch.channels_last)


def _fit(ids, boxes):
    images, targets = _inputs(ids), _targets(ids, boxes)
    model = _network()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS, eta_min=0.0001)
    for _ in range(EPOCHS):
        for indices in torch.randperm(len(ids)).split(32):
            batch, target = _augment(images[indices], targets[indices], int(torch.randint(8, (1,))))
            output = model(batch.contiguous(memory_format=torch.channels_last))
            z, positive = output[:, 0], target[:, 0]
            # Binary focal loss, plus box regression only where a center is labeled.
            signed = z * (positive * 2 - 1)
            focal = F.softplus(-signed) * torch.sigmoid(-signed).square()
            error = F.smooth_l1_loss(output[:, 1:], target[:, 1:], reduction="none", beta=0.25)
            loss = (focal.sum() + (positive[:, None] * error).sum()) / positive.sum().clamp_min(1)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        scheduler.step()
    return model.eval(), int(targets[:, 0].sum())


def _decode(output):
    """Local center peaks followed by nonmaximum suppression, in pixel-edge coordinates."""
    score = output[0].sigmoid()
    maxima = F.max_pool2d(score[None], 3, 1, 1)[0]
    peaks = torch.nonzero((score >= SCORE) & (score == maxima)).tolist()
    result = []
    for y, x in sorted(peaks, key=lambda p: -float(score[p[0], p[1]])):
        dx, dy = output[1:3, y, x].clamp(-0.5, 0.5).tolist()
        cx, cy = STRIDE * (x + 0.5 + dx), STRIDE * (y + 0.5 + dy)
        w, h = (5 * output[3:5, y, x].clamp(-3, 3).exp()).tolist()
        box = [max(0, cx - w), max(0, cy - h), min(SIZE, cx + w), min(SIZE, cy + h)]
        if all(iou(box, prev) <= 0.3 for prev in result):
            result.append(box)
    return result


def _evaluate(ids, boxes, predictions, cutoff):
    rows = []
    overlaps = []
    for sid in ids:
        expected, emitted = boxes[sid], predictions[sid]
        matches = match_boxes(expected, emitted, cutoff)
        overlaps.extend(score for _, _, score in matches)
        rows.append({
            "scene": sid, "truth": len(expected), "predicted": len(emitted),
            "tp": len(matches), "fp": len(emitted) - len(matches), "fn": len(expected) - len(matches),
        })
    tp = len(overlaps)
    fp = sum(row["fp"] for row in rows)
    fn = sum(row["fn"] for row in rows)
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
        "mean_iou": sum(overlaps) / tp if tp else None,
        "count_mae": sum(abs(r["truth"] - r["predicted"]) for r in rows) / len(rows),
        "empty_false_alarm_patches": sum(r["truth"] == 0 and r["predicted"] > 0 for r in rows),
        "per_scene": rows,
    }


def _summary(ids, boxes, predictions):
    score = _evaluate(ids, boxes, predictions, 0.5)
    strict = _evaluate(ids, boxes, predictions, 0.75)
    del strict["per_scene"]
    return {**score, "iou_075": strict}


def _signatures(data):
    """Propose exact overlaps via deterministic hashes of all nonconstant 8 × 8 windows."""
    bands = np.ascontiguousarray(data, dtype=np.float32).view(np.uint32)
    keys = np.zeros(data.shape[:2], np.uint64)
    for band in bands.transpose(2, 0, 1):
        keys = keys * np.uint64(1099511628211) + band
    constant = np.ones_like(keys, dtype=bool)
    # Double the window size three times in each dimension, reusing partial hashes.
    for prime in (1000003, 1000033):
        keys, constant = keys.T, constant.T
        for step in (1, 2, 4):
            a, b = keys[:-step], keys[step:]
            constant = constant[:-step] & constant[step:] & (a == b)
            keys = a * np.uint64(pow(prime, step, 2**64)) + b
    keys[constant] = 0
    return keys


def _overlaps(ids, read, offsets=None):
    """Check every proposed translation against all five bands of the full intersection."""
    hashes = np.stack([_signatures(read(sid)) for sid in ids])
    images, rows, cols = hashes.shape
    flat = hashes.ravel()
    order = flat.argsort()
    ordered = flat[order]
    starts = np.flatnonzero((ordered[:-1] != 0) & (ordered[:-1] == ordered[1:]))
    candidates = set()
    gap = 1
    # A signature shared by three or more patches must generate every pair.
    while starts.size:
        first, second = order[starts], order[starts + gap]
        first, second = np.minimum(first, second), np.maximum(first, second)
        a, y1, x1 = np.unravel_index(first, hashes.shape)
        b, y2, x2 = np.unravel_index(second, hashes.shape)
        codes = ((a * images + b) * (2 * rows) + y1 - y2 + rows) * (2 * cols) + x1 - x2 + cols
        candidates.update(np.unique(codes[a != b]).tolist())
        gap += 1
        starts = starts[starts + gap < len(order)]
        starts = starts[ordered[starts] == ordered[starts + gap]]

    pairs = {}
    for code in sorted(candidates):
        code, x = divmod(code, 2 * cols)
        code, y = divmod(code, 2 * rows)
        a, b = divmod(code, images)
        dx, dy = x - cols, y - rows
        first, second = read(ids[a]), read(ids[b])
        h, w = first.shape[:2]
        left = first[max(0, dy):h + min(0, dy), max(0, dx):w + min(0, dx)]
        right = second[max(0, -dy):h - max(0, dy), max(0, -dx):w - max(0, dx)]
        if np.array_equal(left, right):
            key = (ids[a], ids[b])
            pixels = left.shape[0] * left.shape[1]
            if pixels > pairs.get(key, 0):
                pairs[key] = pixels
                if offsets is not None:
                    offsets[key] = (dx, dy)
    return pairs


def _components(ids, pairs):
    """Collapse connected overlaps using the first lexicographic patch ID, without labels."""
    groups = {sid: sid for sid in ids}
    for a, b in pairs:
        if a in groups and b in groups:
            keep, drop = sorted((groups[a], groups[b]))
            groups = {sid: keep if rep == drop else rep for sid, rep in groups.items()}
    return sorted(set(groups.values()))


def _disagreements(first, second, dx, dy):
    """Count fully contained projected boxes with no intersecting annotation in the other view."""
    disagreements = 0
    for src, dest, sign in ((first, second, -1), (second, first, 1)):
        for box in src:
            x, y, r, b = [v + sign * shift for v, shift in zip(box, (dx, dy, dx, dy))]
            if x >= 0 and y >= 0 and r <= SIZE and b <= SIZE:
                if not any(iou([x, y, r, b], other) > 0 for other in dest):
                    disagreements += 1
    return disagreements


def _dependence(train, test, boxes):
    def read(sid):
        return np.load(CACHE / f"{sid}.npy", allow_pickle=False)

    offsets = {}
    pairs = _overlaps(train + test, read, offsets)
    disagreement = {key: _disagreements(boxes[key[0]], boxes[key[1]], *delta)
                    for key, delta in offsets.items()}
    training_ids = set(train)
    across = sum((a in training_ids) != (b in training_ids) for a, b in pairs)
    if across:
        raise ValueError("Training and evaluation patches share exact pixel overlaps")
    return {
        "method": "Nonconstant 8 × 8 window hashes propose integral translations. Require exact "
                  "agreement over every intersecting pixel in all five source bands. "
                  "Select the smallest ID per connected component without using labels. "
                  "Other spatial or temporal dependence can remain.",
        "pairs": len(pairs), "cross_split_pairs": across,
        "train_pairs": sum(a in training_ids for a, _ in pairs),
        "test_pairs": sum(a not in training_ids for a, _ in pairs),
        "train_components": len(_components(train, pairs)),
        "test_representatives": _components(test, pairs),
        "train_disagreements": sum(n for (a, b), n in disagreement.items() if a in training_ids),
        "test_disagreements": sum(n for (a, b), n in disagreement.items() if a not in training_ids),
        "overlaps": [{"first": a, "second": b, "pixels": n,
                      "disagreements": disagreement[a, b]} for (a, b), n in pairs.items()],
    }


def run(offline=False, threads=5):
    """Replay the original five-thread experiment or the one-thread sensitivity run.

    A seed fixes initialization and minibatch ordering. Floating-point reduction
    order still depends on the CPU, library implementation and thread count.
    """
    if threads not in (1, 5):
        raise ValueError("Choose 5 threads (original) or 1 (sensitivity)")
    prior = torch.get_num_threads()
    try:
        torch.set_num_threads(threads)
        result = _run(offline)
        result["fit"]["intra_op_threads"] = torch.get_num_threads()
        result["fit"]["torch_version"] = str(torch.__version__)
        return result
    finally:
        torch.set_num_threads(prior)


def _run(offline):
    train, test, boxes = _dataset(offline)
    dependence = _dependence(train, test, boxes)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(SEED)
        model, centers = _fit(train, boxes)
    with torch.inference_mode():
        outputs = torch.cat([model(batch) for batch in _inputs(test).split(32)])
        learned = {sid: _decode(output) for sid, output in zip(test, outputs)}
    baseline = {}
    area = np.ones((SIZE, SIZE), dtype=bool)
    for sid in test:
        baseline[sid] = [d["box"] for d in vessels(_rgb(sid), area, area, "patch")]

    def describe(ids):
        return {
            "patches": len(ids), "boxes": sum(len(boxes[sid]) for sid in ids),
            "empty": sum(not boxes[sid] for sid in ids),
        }

    chosen = [sid for sid in test if boxes[sid]][:2] + [sid for sid in test if not boxes[sid]][:1]
    representatives = dependence["test_representatives"]
    dependence.update({
        "test": describe(representatives),
        "learned": _summary(representatives, boxes, learned),
        "baseline": _summary(representatives, boxes, baseline),
    })
    return {
        "source": {
            "url": SOURCE + "/tree/" + REVISION, "revision": REVISION,
            "labels": "Third-party YOLO-derived vessel boxes. Empty patches explicitly marked "
                      "in the manifest. Human review and label completeness unverified.",
            "bands": "B04, B03, B02 only, 128 × 128 patches. No SCL or berth masks.",
        },
        "split": {
            "train": {"group": "DEN/train", **describe(train)},
            "test": {"group": "USA/val", **describe(test)},
        },
        "fit": {
            "architecture": "Six convolutions with batch normalization and ReLU, then a 1 × 1 "
                            "center, offset and log-size head. Square-root RGB inputs.",
            "seed": SEED, "epochs": EPOCHS, "batch_size": 32, "stride": STRIDE,
            "parameters": sum(p.numel() for p in model.parameters()),
            "training_centers": centers, "collisions": describe(train)["boxes"] - centers,
            "score_cutoff": SCORE, "nms_iou": 0.3,
            "optimizer": "AdamW, cosine learning rate from 0.003 to 0.0001",
            "loss": "Binary focal loss (gamma 2) plus smooth L1 box loss on occupied cells.",
        },
        "learned": _summary(test, boxes, learned), "baseline": _summary(test, boxes, baseline),
        "dependence": dependence,
        "scope": "All exported vessel sizes on whole patches. Baseline is the unchanged large-hull "
                 "berth rule applied out of domain. Neither method predicts ship type.",
        "examples": [{"id": sid, "learned": learned[sid], "baseline": baseline[sid]} for sid in chosen],
    }


def render_examples(report, path):
    """Render a local comparison for the first two positive and first empty test IDs."""
    _, test, boxes = _dataset(offline=True)
    canvas = Image.new("RGB", (1008, 1020), "#0e1b28")
    draw = ImageDraw.Draw(canvas)
    title = ImageFont.load_default(size=27)
    label = ImageFont.load_default(size=17)
    small = ImageFont.load_default(size=14)
    draw.text((24, 17), "Vessel localization   /   USA validation patches", font=title, fill="white")
    columns = [("Exported boxes", "#92dcff"), ("Trained CNN", "#68e4c1"), ("Berth rule", "#ffbf79")]
    for col, (name, color) in enumerate(columns):
        draw.text((24 + col * 326, 58), name, font=label, fill=color)
    for row, example in enumerate(report["examples"]):
        sid = example["id"]
        if sid not in test:
            raise ValueError("Example must come from the checked external split")
        top = 88 + 298 * row
        display = (np.sqrt(_rgb(sid).astype(float) / 255) * 255).round().astype(np.uint8)
        image = Image.fromarray(display).resize((264, 264), Image.Resampling.NEAREST)
        for col, candidates in enumerate([boxes[sid], example["learned"], example["baseline"]]):
            left = 24 + col * 326
            canvas.paste(image, (left, top))
            for x1, y1, x2, y2 in candidates:
                scale = 264 / SIZE
                coords = left + scale * x1, top + scale * y1, left + scale * x2, top + scale * y2
                draw.rectangle(coords, outline=columns[col][1], width=2)
            unit = "box" if len(candidates) == 1 else "boxes"
            caption = f"{sid}    ·    {len(candidates)} {unit}"
            draw.text((left, top + 268), caption, font=small, fill="#cbd9e7")
    credit = "SEN2MS optical export   /   jfloresf on Hugging Face   /   Square-root RGB display"
    draw.text((24, 983), credit, font=small, fill="#a4b7c9")
    canvas.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="Require verified cached data")
    parser.add_argument("--save", action="store_true", help="Save local diagnostics under outputs/ships")
    parser.add_argument("--threads", type=int, choices=(1, 5), default=5)
    args = parser.parse_args()
    result = run(offline=args.offline, threads=args.threads)
    encoded = json.dumps(result, indent=2, allow_nan=False)
    if args.save:
        out = ROOT / "outputs/ships"
        if args.threads == 1:
            out /= "single_thread"
        out.mkdir(exist_ok=True, parents=True)
        (out / "metrics.json").write_text(encoded + "\n", encoding="utf-8")
        render_examples(result, out / "comparison.png")
        print("Saved local diagnostics", out)
    else:
        print(encoded)


if __name__ == "__main__":
    main()
