"""Validate exact SAFE objects and construct the predeclared RGB spectral fallback."""

from hashlib import file_digest
from xml.etree import ElementTree

import numpy as np
from PIL import Image


FALLBACK = "S2A_MSIL1C_20220826T100611_N0400_R022_T34VER_20220826T135136"
BANDS = ("B04.jp2", "B03.jp2", "B02.jp2")


def check_header(path, mode):
    with Image.open(path) as im:
        if im.format != "JPEG2000" or im.size != (10980, 10980) or im.mode != mode:
            raise ValueError(f"Unexpected native format for {path}")
    # The container and codestream must agree. Pillow's I;16 denotes the
    # output buffer width, not necessarily the original precision.
    with path.open("rb") as f:
        check_precision(f.read(65536), 8 if mode == "RGB" else 15)


def check_precision(header, bits):
    ihdr = header.index(b"ihdr")
    soc = header.index(b"\xff\x4f\xff\x51")
    n = 3 if bits == 8 else 1
    if (header[ihdr+14] != bits-1
            or int.from_bytes(header[soc+40:soc+42], "big") != n
            or header[soc+42:soc+42+3*n] != bytes([bits-1, 1, 1])*n):
        raise ValueError("Unexpected JP2 precision, signedness or sampling")


def check_product(product, files, urls):
    """Require the Google object digests AND the product's own checksums."""
    manifest = ElementTree.parse(files["manifest.safe"])
    entries = {}
    for stream in manifest.findall(".//{*}byteStream"):
        name = stream.find("{*}fileLocation").get("href").removeprefix("./")
        if name in entries:
            raise ValueError("Repeated object in SAFE")
        entries[name] = stream
    for key, path in files.items():
        if key == "manifest.safe":
            continue
        prefix = urls["manifest.safe"].removesuffix("manifest.safe")
        if not prefix.endswith("/" + product + ".SAFE/") or not urls[key].startswith(prefix):
            raise ValueError("Mixed SAFE products")
        entry = entries[urls[key].removeprefix(prefix)]
        checksum = entry.find("{*}checksum")
        with path.open("rb") as f:
            if (int(entry.get("size")) != path.stat().st_size
                    or checksum.get("checksumName") != "SHA3-256"
                    or file_digest(f, "sha3_256").hexdigest() != checksum.text.lower()):
                raise ValueError(f"SAFE checksum failure for {path}")
    doc = ElementTree.parse(files["MTD_MSIL1C.xml"])
    if doc.findtext(".//{*}PRODUCT_URI") != product + ".SAFE":
        raise ValueError("Unexpected product identity")
    if product != FALLBACK:
        check_header(files["TCI.jp2"], "RGB")
        return (files["TCI.jp2"],)
    with files["TCI.jp2"].open("rb") as f:
        f.seek(257)
        if f.read(5) != b"ustar":
            raise ValueError("Unexpected change to invalid TCI")
    offsets = {n.get("band_id"): int(n.text) for n in doc.findall(".//{*}RADIO_ADD_OFFSET")}
    if (int(doc.findtext(".//{*}QUANTIFICATION_VALUE")) != 10000
            or [offsets[str(k)] for k in (3, 2, 1)] != [-1000]*3):
        raise ValueError("Unexpected L1C calibration")
    paths = tuple(files[key] for key in BANDS)
    for path in paths:
        check_header(path, "I;16")
    return paths


def channel(dn):
    # Exact truncated byte scale: 255 * ((DN - 1000) / 10000) / 0.25.
    scaled = np.clip(dn.astype(np.int32) - 1000, 0, 2500)
    return ((scaled * 255) // 2500).astype(np.uint8)


def native_dn(decoded):
    # Pillow 12.2.0 j2ku_gray_i left-justifies unsigned 15-bit samples.
    if decoded.dtype != np.uint16 or np.any(decoded & 1):
        raise ValueError("Expected left-aligned 15-bit JPEG 2000 samples")
    return decoded >> 1


def open_rgb(paths):
    if len(paths) == 1:
        return Image.open(paths[0])
    if tuple(p.name for p in paths) != BANDS:
        raise ValueError("Expected red, green, blue band order")
    channels = []
    for path in paths:
        with Image.open(path) as source:
            out = np.empty((source.height, source.width), dtype=np.uint8)
            for y in range(0, source.height, 512):
                last = min(source.height, y+512)
                decoded = np.asarray(source.crop((0, y, source.width, last)))
                out[y:last] = channel(native_dn(decoded))
            channels.append(Image.fromarray(out))
    return Image.merge("RGB", channels)
