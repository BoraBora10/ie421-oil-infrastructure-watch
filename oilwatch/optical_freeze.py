"""Reconstruct the existing detector without external images or labels."""

from hashlib import sha256
import json
from pathlib import Path

import torch

from . import refined

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "data/holdout_optical"


def digest(state):
    h = sha256()
    for name, tensor in sorted(state.items()):
        array = tensor.detach().cpu().contiguous().numpy()
        h.update(json.dumps([name, str(array.dtype), array.shape]).encode() + b"\n")
        h.update(array.tobytes())
    return h.hexdigest()


def reconstruct():
    spec = json.loads((CONFIG / "freeze.json").read_text())
    for name, expected in spec["sha256"].items():
        if sha256((ROOT / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Frozen dependency changed: {name}")
    if (str(torch.__version__), refined.SEED, refined.THREADS, refined.EPOCHS) != (
            spec["torch"], spec["seed"], spec["threads"], spec["epochs"]):
        raise ValueError("Frozen environment or training recipe changed")
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(spec["threads"])
        _, split, boxes, _, _ = refined._data(True, development_only=True)
        ids = split["fit"]
        if (len(ids) != spec["fit_count"]
                or sha256("\n".join(ids).encode()).hexdigest() != spec["fit_ids_sha256"]):
            raise ValueError("Unexpected fitting roster")
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(spec["seed"])
            model = refined._fit(ids, {i: boxes[i] for i in ids})
        return model.state_dict()
    finally:
        torch.set_num_threads(previous)


def main():
    state = reconstruct()
    key = digest(state)
    pin = CONFIG / "weights.sha256"
    if pin.exists() and pin.read_text().strip() != key:
        raise ValueError("Reconstructed tensors differ from the recorded run")
    out = ROOT / "outputs/optical"
    out.mkdir(parents=True, exist_ok=True)
    torch.save(state, out / "model.pt")
    print(key)


if __name__ == "__main__":
    main()
