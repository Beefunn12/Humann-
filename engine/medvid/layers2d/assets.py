"""One-time preparation of a layered shot's inputs, cached as files in <video>/prep/ so the prep job runs it
once and the 20 render machines only load PNGs: depth per plate, layers split out of a plate (matte in a box,
hole filled by inpainting), cleaned sprites. Same function runs lazily on a machine that has no cache."""
from __future__ import annotations
import json, os
import numpy as np
import cv2
from . import models


def _read_rgb(path):
    im = cv2.imread(path, cv2.IMREAD_COLOR)
    if im is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def _read_rgba(path):
    im = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if im is None:
        raise FileNotFoundError(path)
    if im.ndim == 2:
        im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGRA)
    if im.shape[2] == 3:
        im = cv2.cvtColor(im, cv2.COLOR_BGR2BGRA)
    return cv2.cvtColor(im, cv2.COLOR_BGRA2RGBA)


def _write(path, rgb_or_rgba):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    code = cv2.COLOR_RGBA2BGRA if rgb_or_rgba.shape[2] == 4 else cv2.COLOR_RGB2BGR
    cv2.imwrite(path, cv2.cvtColor(rgb_or_rgba, code))


def prep_dir(base_dir: str) -> str:
    return os.path.join(base_dir, "prep")


def split_shot(shot_id: str, plate_path: str, splits: list[dict], base_dir: str, force: bool = False):
    """splits: [{'id', 'roi': (x0,y0,x1,y1) normalised}] -> (clean_plate_path, {id: (rgba_path, meta)})"""
    pd = prep_dir(base_dir)
    clean_p = os.path.join(pd, f"{shot_id}__clean.png")
    out, meta_p = {}, os.path.join(pd, f"{shot_id}__split.json")
    if not force and os.path.exists(clean_p) and os.path.exists(meta_p):
        meta = json.load(open(meta_p))
        if all(os.path.exists(os.path.join(pd, f"{shot_id}__{s['id']}.png")) for s in splits) and \
                meta.get("plate") == os.path.basename(plate_path) and meta.get("splits") == splits:
            return clean_p, {s["id"]: (os.path.join(pd, f"{shot_id}__{s['id']}.png"), meta["layers"][s["id"]]) for s in splits}
    rgb = _read_rgb(plate_path)
    h, w = rgb.shape[:2]
    clean = rgb.copy()
    holes = np.zeros((h, w), np.float32)
    layers_meta = {}
    for s in splits:
        x0, y0, x1, y1 = s["roi"]
        roi = (x0 * w, y0 * h, x1 * w, y1 * h)
        a = models.matte(rgb, roi)
        a = np.where(a > 0.02, a, 0).astype(np.float32)
        # keep the largest connected blob (drops stray specks the matte picked up)
        n, lab, st, _ = cv2.connectedComponentsWithStats((a > 0.5).astype(np.uint8))
        if n > 1:
            big = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
            keep = cv2.dilate((lab == big).astype(np.uint8), np.ones((9, 9), np.uint8)).astype(np.float32)
            a = a * keep
        rgba = np.dstack([rgb, (a * 255).astype(np.uint8)])
        ys, xs = np.nonzero(a > 0.05)
        bx0, by0, bx1, by1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
        cx, cy = (bx0 + bx1) / 2 / w, (by0 + by1) / 2 / h
        layer_p = os.path.join(pd, f"{shot_id}__{s['id']}.png")
        _write(layer_p, rgba[by0:by1, bx0:bx1])
        layers_meta[s["id"]] = {"center": [round(cx, 5), round(cy, 5)], "height": round((by1 - by0) / h, 5),
                                "area_frac": round(float((a > 0.5).mean()), 5), "roi": list(s["roi"])}
        holes = np.maximum(holes, a)
        out[s["id"]] = (layer_p, layers_meta[s["id"]])
    clean = models.inpaint(clean, (holes > 0.15).astype(np.float32), grow=max(6, w // 150))
    _write(clean_p, clean)
    json.dump({"plate": os.path.basename(plate_path), "splits": splits, "layers": layers_meta,
               "models": {k: bool(models.model_path(k)) for k in ("matte", "inpaint")}}, open(meta_p, "w"), indent=1)
    return clean_p, out


def depth_for(plate_path: str, base_dir: str, force: bool = False) -> str:
    pd = prep_dir(base_dir)
    stem = os.path.splitext(os.path.basename(plate_path))[0]
    p = os.path.join(pd, f"{stem}.depth.png")
    if force or not os.path.exists(p):
        d = models.depth_map(_read_rgb(plate_path))
        os.makedirs(pd, exist_ok=True)
        cv2.imwrite(p, (d * 65535).astype(np.uint16))
    return p


def read_depth(path: str) -> np.ndarray:
    d = cv2.imread(path, cv2.IMREAD_UNCHANGED).astype(np.float32)
    return d / (65535.0 if d.max() > 255 else 255.0)


def clean_sprite(sprite_path: str, base_dir: str, force: bool = False) -> str:
    pd = prep_dir(base_dir)
    stem = os.path.splitext(os.path.basename(sprite_path))[0]
    p = os.path.join(pd, f"{stem}.clean.png")
    if force or not os.path.exists(p):
        rgba = _read_rgba(sprite_path)
        if rgba[..., 3].min() == 255:  # no alpha: key the green screen, then refine with the matte model
            g = rgba[..., :3].astype(np.int16)
            key = ((g[..., 1] - np.maximum(g[..., 0], g[..., 2])) > 40).astype(np.float32)
            a = models.matte(rgba[..., :3]) if models.session("matte") else 1 - key
            rgba[..., 3] = (np.clip(a * (1 - key), 0, 1) * 255).astype(np.uint8)
        rgba = models.despill(rgba)
        ys, xs = np.nonzero(rgba[..., 3] > 8)
        rgba = rgba[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        _write(p, rgba)
    return p


def contact_sheet(base_dir: str, out: str | None = None):
    """QC image of every prepared layer over a checkerboard, for a human/agent look before rendering."""
    pd = prep_dir(base_dir)
    files = sorted(f for f in os.listdir(pd) if f.endswith(".png") and "__" in f and not f.endswith(("__clean.png", ".depth.png")))
    files += sorted(f for f in os.listdir(pd) if f.endswith(".clean.png"))
    tiles = []
    for f in files:
        im = _read_rgba(os.path.join(pd, f)).astype(np.float32) / 255
        k = 220 / max(im.shape[:2])
        im = cv2.resize(im, (max(2, int(im.shape[1] * k)), max(2, int(im.shape[0] * k))))
        yy, xx = np.mgrid[0:im.shape[0], 0:im.shape[1]]
        chk = (((yy // 12) + (xx // 12)) % 2 * 0.25 + 0.5)[..., None]
        comp = im[..., :3] * im[..., 3:] + chk * (1 - im[..., 3:])
        tile = np.ones((240, 240, 3), np.float32) * 0.2
        tile[10:10 + comp.shape[0], 10:10 + comp.shape[1]] = comp
        cv2.putText(tile, f[:30], (4, 236), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (1, 1, 0), 1)
        tiles.append(tile)
    if not tiles:
        return None
    rows = [np.hstack(tiles[i:i + 6] + [np.zeros((240, 240, 3), np.float32)] * (6 - len(tiles[i:i + 6])))
            for i in range(0, len(tiles), 6)]
    sheet = (np.vstack(rows) * 255).astype(np.uint8)
    out = out or os.path.join(pd, "mattes.jpg")
    cv2.imwrite(out, cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
    return out
