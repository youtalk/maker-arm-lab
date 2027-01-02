"""Train the brick reader (``reader.py``) on the pictures of ``scripts/mj_reader_set.py``.

    python perception_stack/train_reader.py --train DIR [DIR ...] --held DIR --out reader.pt

Every DIR holds ``<seed>.jsonl`` files and the pictures they name. The pictures get a new room
light, white balance, blur, noise and dirt at each look, for the simulator's are too clean. The
network starts from ImageNet's ResNet-34 (``--no_pretrained`` starts from nothing, for a machine
with no network). It writes ``--out`` after every epoch: the weights in half precision with the
epoch and the held-out read, whose numbers are ``score``'s. Prints ``READER_TRAIN_OK {...}`` or
``READER_TRAIN_FAIL {...}`` once and exits through ``os._exit``."""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

_spec = importlib.util.spec_from_file_location("reader", Path(__file__).with_name("reader.py"))
reader = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(reader)

SEEN_MIN = 0.35
"""A part that the camera sees less of is neither asked for nor counted as wrong."""
SQUARE = 1.12
"""Under this length over width a part has two headings that are both right."""
POSITIVE = 0.6
"""The cells of a part's blob over this height learn its numbers, not its middle one alone."""
NEAR_M = 0.006
"""``score``: how far off a found part's centre may be to count."""


def targets(row: dict) -> dict[str, np.ndarray]:
    """The learning targets of one picture's line: ``heat`` (GRID, GRID) with a blob per part,
    ``mask`` 0 where a barely seen part lies, and for each cell of a blob's top the numbers of its
    part (``cells`` (N,), ``weight`` (N,), ``real`` (N, 9), ``other`` (N, 9) the same for the other
    heading of a square part, ``kind`` (N,), ``state`` (N,))."""
    g, s = reader.GRID, reader.STRIDE
    heat, mask = np.zeros((g, g), np.float32), np.ones((g, g), np.float32)
    cy, cx = np.mgrid[0:g, 0:g] + 0.5
    best = np.zeros((g, g), np.float32)
    owner = np.full((g, g), -1)
    for i, p in enumerate(row["parts"]):
        u, v = reader.middle_in_view(p["centre"], row["camera"]) / s
        length, width = (a / reader.PX_M / s for a in p["size"][:2])
        sigma = max(0.9, 0.16 * (width + min(length, 2 * width)) / 2)
        blob = np.exp(-((cx - u) ** 2 + (cy - v) ** 2) / (2 * sigma**2)).astype(np.float32)
        if p["seen"] < SEEN_MIN:
            mask[blob > 0.3] = 0.0
            continue
        col, line = int(u), int(v)
        if 0 <= col < g and 0 <= line < g:
            blob[line, col] = 1.0
        mine = blob > best
        best[mine], owner[mine] = blob[mine], i
        heat = np.maximum(heat, blob)
    mask[heat >= POSITIVE] = 1.0
    lines, cols = np.nonzero((owner >= 0) & (best >= POSITIVE))
    real, other, kind, state = [], [], [], []
    for line, col in zip(lines, cols):
        p = row["parts"][owner[line, col]]
        at = reader.to_base(((col + 0.5) * s, (line + 0.5) * s))
        x, y = (np.array(p["centre"][:2]) - at) * 1e3 / reader.MM_SCALE
        z = p["centre"][2] * 100
        size = [a * 1e3 / reader.MM_SCALE for a in p["size"]]
        c, n = math.cos(2 * p["yaw"]), math.sin(2 * p["yaw"])
        real.append([x, y, z, *size, c, n, p["seen"]])
        swap = size[0] < SQUARE * size[1]
        other.append([x, y, z, size[1], size[0], size[2], -c, -n, p["seen"]] if swap else real[-1])
        kind.append(reader.KINDS.index(p["kind"]))
        state.append(reader.STATES.index(p["state"]))
    return {
        "heat": heat,
        "mask": mask,
        "cells": (lines * g + cols).astype(np.int64),
        "weight": best[lines, cols],
        "real": np.array(real, np.float32).reshape(-1, 9),
        "other": np.array(other, np.float32).reshape(-1, 9),
        "kind": np.array(kind, np.int64),
        "state": np.array(state, np.int64),
    }


class Pictures(torch.utils.data.Dataset):
    def __init__(self, folders):
        self.rows = []
        for folder in map(Path, folders):
            for file in sorted(folder.rglob("*.jsonl")):
                lines = (line for line in file.read_text().splitlines() if line.strip())
                self.rows += [(file.parent / r["picture"], r) for r in map(json.loads, lines)]
        if not self.rows:
            raise ValueError(f"no pictures in {[str(f) for f in folders]}")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        file, row = self.rows[i]
        rgb = np.asarray(Image.open(file).convert("RGB"))
        return torch.from_numpy(rgb.copy()).permute(2, 0, 1), targets(row)


def collate(items):
    """A batch: the pictures, the maps, and the cells of all pictures in one list each, with the
    number of their picture."""
    images, rows = zip(*items)
    out = {k: torch.from_numpy(np.stack([r[k] for r in rows])) for k in ("heat", "mask")}
    for k in ("cells", "weight", "real", "other", "kind", "state"):
        out[k] = torch.from_numpy(np.concatenate([r[k] for r in rows]))
    out["of"] = torch.from_numpy(np.repeat(np.arange(len(rows)), [len(r["cells"]) for r in rows]))
    return torch.stack(images), out


def _blur(x, sigma: float):
    radius = max(1, round(2 * sigma))
    at = torch.arange(-radius, radius + 1, device=x.device, dtype=x.dtype)
    line = torch.exp(-(at**2) / (2 * sigma**2))
    line = (line / line.sum()).view(1, 1, 1, -1).repeat(3, 1, 1, 1)
    x = F.conv2d(F.pad(x, (radius,) * 2 + (0, 0), mode="reflect"), line, groups=3)
    line = line.transpose(2, 3)
    return F.conv2d(F.pad(x, (0, 0) + (radius,) * 2, mode="reflect"), line, groups=3)


def dirty(x):
    """(N, 3, H, W) in 0..1 as a real room and camera could have shown it. The geometry stays."""
    n, device = len(x), x.device

    def draw(lo, hi, *shape):
        return torch.empty(n, *shape, 1, 1, device=device).uniform_(lo, hi)

    def field(cells, lo, hi, channels=1):  # slow changes over the picture
        small = torch.empty(n, channels, cells, cells, device=device).uniform_(lo, hi)
        return F.interpolate(small, x.shape[-2:], mode="bicubic", align_corners=False)

    x = x.clamp(1e-4, 1) ** draw(0.6, 1.7, 1)
    x = x * field(3, 0.75, 1.25) * draw(0.4, 1.5, 1) * draw(0.82, 1.18, 3)
    grey = x.mean(1, keepdim=True)
    x = grey + (x - grey) * draw(0.5, 1.5, 1)
    x = x + draw(-0.06, 0.06, 1)
    x = x + field(24, -1.0, 1.0) * draw(0.0, 0.05, 1)  # grain of a desk, dust, compression
    sigma = float(torch.empty(1).uniform_(0.0, 2.7))
    if sigma > 0.3:
        x = _blur(x, sigma)
    elif torch.rand(1) < 0.5:  # a camera's own sharpening
        x = x + (x - _blur(x, 1.0)) * draw(0.0, 1.0, 1)
    return (x + torch.randn_like(x) * draw(0.0, 0.03, 1)).clamp(0, 1)


def loss_of(out: dict, want: dict) -> tuple[torch.Tensor, dict]:
    """The sum of the heads' losses, and each of them as a number."""
    p = out["heat"][:, 0].float().sigmoid().clamp(1e-5, 1 - 1e-5)
    heat = want["heat"]
    at = heat >= 1.0
    hit = ((1 - p) ** 2 * p.log())[at].sum()
    miss = ((1 - heat) ** 4 * p**2 * (1 - p).log() * want["mask"])[~at].sum()
    parts = {"heat": -(hit + miss) / at.sum().clamp(min=1)}
    weight = want["weight"]
    whole = weight.sum().clamp(min=1)

    def taken(name):
        return out[name].float().flatten(2)[want["of"], :, want["cells"]]

    got = torch.cat([taken(k) for k in ("xy", "z", "size", "turn", "seen")], dim=1)
    scale = got.new_tensor([2.0, 2.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.5])
    off = [
        (F.smooth_l1_loss(got, want[k], reduction="none", beta=0.05) * scale).sum(1)
        for k in ("real", "other")
    ]
    parts["numbers"] = (torch.minimum(*off) * weight).sum() / whole
    for name in ("kind", "state"):
        each = F.cross_entropy(taken(name), want[name], reduction="none")
        parts[name] = 0.3 * (each * weight).sum() / whole
    return sum(parts.values()), {k: float(v.detach()) for k, v in parts.items()}


def match(found: list[dict], row: dict) -> list[tuple[dict, dict | None]]:
    """Each part of a picture's line with the found one nearest to it, or None over ``NEAR_M``. A
    found part serves one alone, the nearest pairs first."""
    pairs = sorted(
        (math.dist(f["centre"][:2], p["centre"][:2]), i, j)
        for i, p in enumerate(row["parts"])
        for j, f in enumerate(found)
    )
    mine, used = {}, set()
    for d, i, j in pairs:
        if d <= NEAR_M and i not in mine and j not in used:
            mine[i] = j
            used.add(j)
    return [(p, found[mine[i]] if i in mine else None) for i, p in enumerate(row["parts"])]


def score(pictures: list[tuple[list[dict], dict]]) -> dict:
    """What the reader finds: the share of the parts seen well (``recall``), the share of its
    answers that are a part (``precision``), and over the found ones the median errors of place,
    size and heading and the shares of a right footprint (each side within 3 mm), kind and state."""
    asked = hit = answers = wrong = 0
    place, sizes, turns, right, kinds, states = [], [], [], [], [], []
    for found, row in pictures:
        pairs = match(found, row)
        ok = [(p, f) for p, f in pairs if f is not None]
        answers, wrong = answers + len(found), wrong + len(found) - len(ok)
        clear = [(p, f) for p, f in pairs if p["seen"] >= 0.6]
        asked, hit = asked + len(clear), hit + sum(f is not None for _, f in clear)
        for p, f in ((p, f) for p, f in clear if f is not None):
            place.append(1e3 * math.dist(p["centre"][:2], f["centre"][:2]))
            side = [abs(a - b) * 1e3 for a, b in zip(sorted(p["size"][:2]), sorted(f["size"][:2]))]
            sizes.append(max(side))
            right.append(max(side) <= 3.0)
            if p["size"][0] >= SQUARE * p["size"][1]:
                off = abs(p["yaw"] - f["yaw"]) % math.pi
                turns.append(math.degrees(min(off, math.pi - off)))
            kinds.append(p["kind"] == f["kind"])
            states.append(p["state"] == f["state"])

    def mid(values):
        return round(float(np.median(values)), 2) if values else None

    def share(values):
        return round(float(np.mean(values)), 4) if values else None

    return {
        "pictures": len(pictures),
        "parts": asked,
        "recall": round(hit / max(asked, 1), 4),
        "precision": round(1 - wrong / max(answers, 1), 4),
        "place_mm": mid(place),
        "size_mm": mid(sizes),
        "turn_deg": mid(turns),
        "footprint": share(right),
        "kind": share(kinds),
        "state": share(states),
    }


@torch.inference_mode()
def read(net, data, device: str, batch: int, workers: int) -> dict:
    """``score`` of ``net`` on the pictures of ``data``, as they are."""
    net.eval()
    loader = torch.utils.data.DataLoader(data, batch, num_workers=workers, collate_fn=collate)
    found = []
    for x, _ in loader:
        with torch.autocast(device, torch.bfloat16, enabled=device == "cuda"):
            out = net(x.to(device).float() / 255)
        found += reader.decode(out)
    return score([(f, row) for f, (_, row) in zip(found, data.rows)])


def train(args) -> dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    data, held = Pictures(args.train), Pictures([args.held])
    net = reader.net(pretrained=not (args.no_pretrained or args.start)).to(device)
    if args.start:
        net.load_state_dict(torch.load(args.start, map_location=device, weights_only=True)["net"])
    loader = torch.utils.data.DataLoader(
        data,
        args.batch,
        shuffle=True,
        drop_last=True,
        num_workers=args.workers,
        collate_fn=collate,
        pin_memory=device == "cuda",
        persistent_workers=args.workers > 0,
    )
    steps = args.epochs * len(loader)
    if not steps:
        raise ValueError(f"{len(data)} pictures do not fill one batch of {args.batch}")
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.02)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=steps, pct_start=0.1)
    started, result = time.monotonic(), {}
    for epoch in range(args.epochs):
        net.train()
        for i, (x, want) in enumerate(loader):
            x = dirty(x.to(device, non_blocking=True).float() / 255)
            want = {k: v.to(device, non_blocking=True) for k, v in want.items()}
            with torch.autocast(device, torch.bfloat16, enabled=device == "cuda"):
                out = net(x)
            loss, each = loss_of(out, want)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"loss {each} at epoch {epoch} step {i}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            plan.step()
            if i % args.log == 0:
                row = {"epoch": epoch, "step": i, "of": len(loader), "loss": round(float(loss), 3)}
                row |= {k: round(v, 3) for k, v in each.items()}
                print(json.dumps(row | {"s": round(time.monotonic() - started)}), flush=True)
        result = read(net, held, device, args.batch, args.workers) | {"epoch": epoch}
        print("held " + json.dumps(result), flush=True)
        half = {k: v.half() if v.is_floating_point() else v for k, v in net.state_dict().items()}
        part = Path(f"{args.out}.part")
        torch.save({"net": half, "held": result, "heads": reader.HEADS}, part)
        part.replace(args.out)
    return result | {"out": str(args.out), "seconds": round(time.monotonic() - started)}


class _TokenEmittingParser(argparse.ArgumentParser):
    def error(self, message: str):
        self.print_usage(sys.stderr)
        print("READER_TRAIN_FAIL " + json.dumps({"reason": "usage", "detail": message}), flush=True)
        os._exit(2)


def parse_args(argv=None) -> argparse.Namespace:
    parser = _TokenEmittingParser(description=__doc__)
    parser.add_argument("--train", nargs="+", required=True)
    parser.add_argument("--held", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log", type=int, default=50)
    parser.add_argument("--no_pretrained", action="store_true")
    parser.add_argument("--start", help="weights of an earlier run to go on from")
    return parser.parse_args(argv)


def main(argv=None) -> None:
    code = 1
    try:
        print("READER_TRAIN_OK " + json.dumps(train(parse_args(argv))), flush=True)
        code = 0
    except Exception as err:  # noqa: BLE001  one token on every path
        traceback.print_exc()
        reason = {"reason": type(err).__name__, "detail": str(err)}
        print("READER_TRAIN_FAIL " + json.dumps(reason), flush=True)
    finally:
        sys.stdout.flush()
        os._exit(code)


if __name__ == "__main__":
    main()
