"""Pinned Finnish optical imagery. Prediction needs no access to reference layers."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import md5, sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from xml.etree import ElementTree

import numpy as np
from .optical_source import check_product, open_rgb
import torch

from . import refined
from .optical_freeze import CONFIG, ROOT, digest
from .retrieval import _session

CACHE = ROOT / "data/cache/optical"
OUT = ROOT / "outputs/optical"
AXIS = tuple(range(512, 9000, 2048))
WINDOW = 1024


def read(name):
    return json.loads(name.read_text(encoding="utf-8"))


def file_sha(path):
    with path.open("rb") as stream:
        h = sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
        return h.hexdigest()


def fetch(path, spec, offline):
    """Validate public object digests before use. Never unpack an archive."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.is_file():
        if offline:
            raise FileNotFoundError(path)
        with NamedTemporaryFile(dir=path.parent, delete=False) as f:
            tmp = Path(f.name)
        try:
            with _session() as session, tmp.open("wb") as f:
                with session.get(spec["url"], stream=True, timeout=(15, 90)) as r:
                    r.raise_for_status()
                    for block in r.iter_content(1024 * 1024):
                        f.write(block)
                        if f.tell() > spec["size"]:
                            raise ValueError("Larger than pinned source")
            check(tmp, spec)
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    check(path, spec)
    return path


def check(path, spec):
    h = md5(usedforsecurity=False)  # Provider checksum for download integrity.
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    if path.stat().st_size != spec["size"] or h.hexdigest() != spec["md5"]:
        raise ValueError(f"Source integrity failure for {path}")


def image_files(item, offline):
    product = item["product"]
    specs = {k: v for k, v in item.items() if k != "product"}
    specs.update(read(CONFIG / "safe.json")[product])
    urls = {k: spec["url"] for k, spec in specs.items()}
    if not all(url.startswith("https://storage.googleapis.com/gcp-public-data-sentinel-2/tiles/34/")
               and "/" + product + ".SAFE/" in url for url in urls.values()):
        raise ValueError("Product mismatch")
    files = {k: fetch(CACHE / product / k, spec, offline) for k, spec in specs.items()}
    grid(files["MTD_TL.xml"], product)
    return files["MTD_TL.xml"], check_product(product, files, urls)


def prepare(offline):
    items = read(CONFIG / "sources.json")["images"]
    with ThreadPoolExecutor(max_workers=3) as pool:
        return list(pool.map(lambda item: image_files(item, offline), items))


def grid(path, product):
    root = ElementTree.parse(path).getroot()
    tile = product.split("_")[5]
    baseline = product.split("_")[3]
    tile_id = root.findtext(".//{*}TILE_ID")
    time = root.findtext(".//{*}SENSING_TIME")
    pos = root.find('.//{*}Geoposition[@resolution="10"]')
    size = root.find('.//{*}Size[@resolution="10"]')
    if (root.findtext(".//{*}HORIZONTAL_CS_CODE") != "EPSG:32634"
            or not tile_id.endswith(tile + "_" + baseline[:3] + "." + baseline[3:])
            or product.split("_")[6] not in tile_id
            or time[:10].replace("-", "") != product.split("_")[2][:8]
            or [int(size.findtext("{*}" + k)) for k in ("NROWS", "NCOLS")] != [10980]*2):
        raise ValueError("Unexpected grid or scene identity")
    transform = [int(pos.findtext("{*}" + k)) for k in ("ULX", "ULY", "XDIM", "YDIM")]
    if transform != [499980, {"T34VEN": 6800040, "T34VER": 7100040}[tile], 10, -10]:
        raise ValueError("Unexpected transform")
    return transform


def starts(n):
    last = max(n - 128, 0)
    return sorted(set(range(0, last + 1, 96)) | {last})


def merge(hits, width, height):
    """Translate before calling this function. Suppression is across overlapping tiles."""
    kept = []
    for score, (l, t, r, b) in sorted(hits, key=lambda item: -item[0]):
        if not (0 <= l + r < 2*width and 0 <= t + b < 2*height):
            continue
        box = [max(l, 0), max(t, 0), min(r, width), min(b, height)]
        if all(r <= prev[0] or b <= prev[1] or l >= prev[2] or t >= prev[3]
               or refined.iou(box, prev) <= 0.30 for _, prev in kept):
            kept.append([score, box])
    return kept


def predict(model, rgb):
    h, w = rgb.shape[:2]
    offsets = [(x, y) for y in starts(h) for x in starts(w)]
    image = np.pad(rgb, ((0, max(128-h, 0)), (0, max(128-w, 0)), (0, 0)), mode="edge")
    chips = np.stack([image[y:y+128, x:x+128] for x, y in offsets])
    inputs = torch.from_numpy(chips).permute(0, 3, 1, 2).float().div_(255).sqrt_()
    results = refined._infer(model, offsets, inputs=inputs)
    return merge([(s, [l+x, t+y, r+x, b+y]) for (x, y), hits in results.items()
                  for s, (l, t, r, b) in hits if s >= 0.40], w, h)


def eligible(nonblack):
    return nonblack * 100 >= 95 * WINDOW**2


def scan(model, product, paths):
    xml, channels = paths
    scene = dict(product=product, grid=grid(xml, product), windows=[],
                 inputs_sha256=[file_sha(f) for f in (xml, *channels)])
    with open_rgb(channels) as image:
        if image.mode != "RGB" or image.size != (10980, 10980):
            raise ValueError("Expected native RGB grid")
        for y in AXIS:
            for x in AXIS:
                rgb = np.asarray(image.crop((x, y, x+WINDOW, y+WINDOW)))
                n = int(np.count_nonzero(rgb.any(axis=2)))
                scene["windows"].append(dict(x=x, y=y, nonblack=n,
                    sha256=sha256(rgb.tobytes()).hexdigest(),
                    predictions=predict(model, rgb) if eligible(n) else None))
    return scene


def pin_inputs():
    spec = read(CONFIG / "freeze.json")
    if (str(torch.__version__), spec["threads"], spec["confidence"], spec["nms_iou"],
            spec["iou"]) != (spec["torch"], 5, 0.4, 0.3, [0.5, 0.75]):
        raise ValueError("Frozen runtime or decision rule changed")
    for name, expected in spec["sha256"].items():
        if file_sha(ROOT / name) != expected:
            raise ValueError(f"Changed frozen dependency {name}")
    pins = {name: file_sha(CONFIG / name) for name in
            ("selection.md", "sources.json", "freeze.json", "protocol.md",
             "safe.json", "fallback.md")}
    pins["weights"] = (CONFIG / "weights.sha256").read_text().strip()
    pins["inference"] = file_sha(Path(__file__))
    pins["source_adapter"] = file_sha(ROOT / "oilwatch/optical_source.py")
    pins["reconstruction"] = file_sha(ROOT / "oilwatch/optical_freeze.py")
    return pins


def write_once(path, obj):
    text = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    with path.open("x", encoding="utf-8") as f:
        f.write(text)
    return file_sha(path)


def run(offline, directory=OUT):
    pins = pin_inputs()
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "predictions.json").exists():
        raise FileExistsError("Preserving completed predictions. Use a fresh replay directory.")
    lock = directory / "inputs.json"
    if not lock.exists():
        write_once(lock, pins)
    if read(lock) != pins:
        raise ValueError("Run inputs changed")
    state = torch.load(OUT / "model.pt", weights_only=True, map_location="cpu")
    if digest(state) != pins["weights"]:
        raise ValueError("Wrong model state")
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(5)
        model = refined.Pyramid().to(memory_format=torch.channels_last).eval()
        model.load_state_dict(state, strict=True)
        scenes = []
        for item, paths in zip(read(CONFIG / "sources.json")["images"], prepare(offline), strict=True):
            product = item["product"]
            print("Scanning", product, flush=True)
            scenes.append(scan(model, product, paths))
        key = write_once(directory / "predictions.json", dict(pins=pins, scenes=scenes))
        with (directory / "predictions.sha256").open("x") as f:
            f.write(key + "\n")
        print("Ledger SHA-256", key)
    finally:
        torch.set_num_threads(previous)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--run", type=Path, default=OUT)
    args = parser.parse_args()
    run(args.offline, args.run)
