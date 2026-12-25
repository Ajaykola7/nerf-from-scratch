"""Score every trained run on 16 viewpoints it never saw, against the ray tracer.

    python3 evaluate.py

Colour: PSNR and SSIM over whole pictures, and PSNR on the pixels of the glossy ball (whose highlight moves with the
viewer) and of the striped ball (fine detail). Geometry: the error of the rendered distance on pixels where the true
ray hits something, for the floor and for the objects standing on it, and how much of the light the floor stops (a
solid floor stops all of it). Writes results/evaluation.json.
"""

from __future__ import annotations

import json
import pathlib
import time

import numpy as np
import torch

from nerf import render, scene
from train import RUNS, SIZE, load, pick_device

ROOT = pathlib.Path(__file__).resolve().parent
TEST_VIEWS, TEST_SEED = 16, 1


def test_set(size=SIZE, views=TEST_VIEWS):
    data = scene.dataset(views, size, seed=TEST_SEED)
    which = []
    for pose in data["poses"]:
        origins, directions = scene.camera_rays(pose.astype(float), size, data["focal"])
        which.append(scene.objects(origins.reshape(-1, 3), directions.reshape(-1, 3)).reshape(size, size))
    return {**data, "objects": np.stack(which)}


def score(model, data, device):
    truth, depth_truth = torch.from_numpy(data["images"]), torch.from_numpy(data["depths"])
    begin = time.perf_counter()
    shots = [model.picture(torch.from_numpy(pose).to(device), truth.shape[1], data["focal"]) for pose in data["poses"]]
    seconds = (time.perf_counter() - begin) / len(shots)
    images, depths, opacity = (torch.stack([s[k].cpu() for s in shots]) for k in range(3))
    which = torch.from_numpy(data["objects"])
    surface, floor = torch.isfinite(depth_truth), which == 0
    off = (depths - depth_truth).abs()
    return {"psnr": float(np.mean([render.psnr(a, b) for a, b in zip(images, truth)])),
            "ssim": render.ssim(images.permute(0, 3, 1, 2), truth.permute(0, 3, 1, 2)),
            "psnr_glossy_ball": render.psnr(images[which == 2], truth[which == 2]),
            "psnr_striped_ball": render.psnr(images[which == 3], truth[which == 3]),
            "depth_error": float(off[surface].mean()), "depth_error_median": float(off[surface].median()),
            "depth_error_floor": float(off[floor].mean()), "depth_error_objects": float(off[surface & ~floor].mean()),
            "floor_opacity": float(opacity[floor].mean()), "seconds_per_picture": seconds}


def main():
    device = pick_device()
    data = test_set()
    results = {}
    for run in RUNS:
        path = ROOT / f"weights/{run}.pt"
        if not path.exists():
            continue
        model = load(path, device)[0]
        training = json.loads((ROOT / f"results/training_{run}.json").read_text())
        results[run] = {**{k: training[k] for k in ("photographs", "steps", "minutes", "parameters")}, **score(model, data, device)}
        r = results[run]
        print(f"{run}: {r['psnr']:.2f} dB, SSIM {r['ssim']:.3f}, glossy ball {r['psnr_glossy_ball']:.2f} dB, striped ball {r['psnr_striped_ball']:.2f} dB, "
              f"depth error {100 * r['depth_error']:.1f} cm (median {100 * r['depth_error_median']:.1f}; floor {100 * r['depth_error_floor']:.1f}, "
              f"objects {100 * r['depth_error_objects']:.1f}), floor stops {100 * r['floor_opacity']:.1f}% of the light, {r['photographs']} photographs, "
              f"{r['minutes']:.1f} min to train, {r['seconds_per_picture']:.2f} s a picture", flush=True)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/evaluation.json").write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
