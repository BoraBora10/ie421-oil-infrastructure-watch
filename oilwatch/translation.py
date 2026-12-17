"""Calibration-only translation stress test. All evaluated boxes remain fully in view."""

import json

import torch

from . import refined, ship_boxes


def translate(inputs, offset):
    if not 0 < abs(offset) < inputs.shape[-1]:
        raise ValueError("Expected a nonzero sub-image translation")
    out = inputs.flatten(2).median(dim=-1).values[:, :, None, None].expand_as(inputs).clone()
    if offset > 0:
        out[:, :, :, offset:] = inputs[:, :, :, :-offset]
    else:
        out[:, :, :, :offset] = inputs[:, :, :, -offset:]
    return out


def measure():
    _, split, boxes, _, _ = refined._data(True, development_only=True)
    fit, dev = split["fit"], split["calibration"]
    model = refined._fit(fit, {sid: boxes[sid] for sid in fit})
    fixed = refined._calibrate(dev, boxes, refined._infer(model, dev))["threshold"]
    ids = [i for i in dev if all(a >= 16 and c <= 112 for a, _, c, _ in boxes[i])]
    x = ship_boxes._inputs(ids)
    results = {}
    for dx in (0, -16, 16):
        images = translate(x, dx) if dx else x
        truth = {i: [[a + dx, b, c + dx, d] for a, b, c, d in boxes[i]] for i in ids}
        pred = refined._filter(refined._infer(model, ids, images), fixed)
        results[str(dx)] = ship_boxes._summary(ids, truth, pred)
    return {
        "method": "Original, 16 px left and 16 px right on identical calibration patches. "
                  "Fill uncovered columns with each patch's per-channel median. "
                  "Exclude patches where any reference could be cropped. No wrapped edges.",
        "threshold": fixed, "patches": len(ids), "empty": sum(not boxes[i] for i in ids),
        "boxes": sum(len(boxes[i]) for i in ids), "results": results,
    }


def main():
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(refined.THREADS)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(refined.SEED)
            report = measure()
    finally:
        torch.set_num_threads(previous)
    path = ship_boxes.ROOT / "outputs/refined/translation.json"
    refined._save(json.dumps(report, indent=2, allow_nan=False) + "\n", path)
    print("Saved", path)


if __name__ == "__main__":
    main()
