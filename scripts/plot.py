"""The pictures in the README.

    python3 scripts/plot.py        (after evaluate.py)

docs/overview.png   scores from results/evaluation.json
docs/renders.png    views no run was trained on: the ray tracer's picture and depth next to each run's
docs/turntable.gif  a flight around the scene, rendered by the hash-grid model
"""

import argparse
import json
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

NAMES = {"nerf": "NeRF", "nerf-no-encoding": "NeRF, raw coordinates", "nerf-no-direction": "NeRF, no viewing direction",
         "nerf-uniform": "NeRF, one sampling pass", "nerf-white-background": "NeRF, white background only", "hash": "Hash grid",
         "hash-white-background": "Hash grid, white background only", "hash-32": "Hash grid, 32 photos", "hash-16": "Hash grid, 16 photos",
         "hash-8": "Hash grid, 8 photos"}
COLOURS = {"nerf": "#1a73e8", "nerf-no-encoding": "#9aa0a6", "nerf-no-direction": "#8ab4f8", "nerf-uniform": "#aecbfa", "nerf-white-background": "#c6dafc",
           "hash": "#d93025", "hash-white-background": "#f6aea9", "hash-32": "#e66a5e", "hash-16": "#f28b82", "hash-8": "#f6aea9"}


def short(run):
    """A name that fits under a bar: one or two words to a line."""
    words, lines = NAMES[run].replace(",", ":").split(), [""]
    for word in words:
        if lines[-1] and (lines[-1].endswith(":") or len(lines[-1]) + len(word) > 10):
            lines.append("")
        lines[-1] = (lines[-1] + " " + word).strip()
    return "\n".join(lines)


def overview(results, out):
    runs = [r for r in NAMES if r in results]
    figure, ((quality, parts), (depth, views)) = plt.subplots(2, 2, figsize=(13, 9.4))
    main = [r for r in runs if not r[-1].isdigit()]
    y = np.arange(len(main))
    quality.barh(y, [results[r]["psnr"] for r in main], color=[COLOURS[r] for r in main])
    for i, r in enumerate(main):
        quality.text(results[r]["psnr"] + 0.2, i, f"{results[r]['psnr']:.1f} dB, {results[r]['minutes']:.0f} min", va="center", fontsize=9)
    quality.set_yticks(y)
    quality.set_yticklabels([NAMES[r] for r in main])
    quality.invert_yaxis()
    quality.set_xlim(0, max(results[r]["psnr"] for r in main) * 1.4)
    quality.set_xlabel("PSNR on 16 unseen views (dB, higher is better)")
    quality.set_title("Picture quality, and time to train")
    width = 0.38
    parts.bar(y - width / 2, [results[r]["psnr_glossy_ball"] for r in main], width, color="#9334e6", label="glossy ball (highlight moves with the viewer)")
    parts.bar(y + width / 2, [results[r]["psnr_striped_ball"] for r in main], width, color="#12b5cb", label="striped ball (fine detail)")
    parts.set_ylim(0, 1.22 * max(max(results[r]["psnr_glossy_ball"], results[r]["psnr_striped_ball"]) for r in main))
    parts.set_xticks(y)
    parts.set_xticklabels([short(r) for r in main], fontsize=8)
    parts.set_ylabel("PSNR on that object's pixels (dB)")
    parts.set_title("Where each part of the method matters")
    parts.legend(frameon=False, fontsize=8.5, loc="upper left")
    depth.bar(y - width / 2, [100 * results[r]["depth_error_floor"] for r in main], width, color="#5f6368", label="floor (the number: how much of the light it stops)")
    depth.bar(y + width / 2, [100 * results[r]["depth_error_objects"] for r in main], width, color="#f29900", label="objects standing on it")
    for i, r in enumerate(main):
        depth.text(i - width / 2, 100 * results[r]["depth_error_floor"], f"{100 * results[r]['floor_opacity']:.0f}%", ha="center", va="bottom", fontsize=7.5)
    depth.set_ylim(0, 1.3 * 100 * max(max(results[r]["depth_error_floor"], results[r]["depth_error_objects"]) for r in main))
    depth.set_xticks(y)
    depth.set_xticklabels([short(r) for r in main], fontsize=8)
    depth.set_ylabel("mean error of the rendered distance (cm)")
    depth.set_title("Geometry, against the ray tracer's distances")
    depth.legend(frameon=False, fontsize=8.5, loc="upper left")
    counted = sorted((results[r]["photographs"], r) for r in runs if r == "hash" or r[-1].isdigit())
    views.plot([c for c, _ in counted], [results[r]["psnr"] for _, r in counted], "o-", color=COLOURS["hash"], lw=2, label="unseen views")
    views.set_xscale("log", base=2)
    views.set_xticks([c for c, _ in counted])
    views.set_xticklabels([str(c) for c, _ in counted])
    views.set_xlabel("photographs to learn from")
    views.set_ylabel("PSNR on 16 unseen views (dB)")
    views.set_title("Hash grid: fewer photographs")
    for axis in (quality, parts, depth, views):
        axis.grid(alpha=0.25)
        axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    figure.savefig(out, dpi=120, metadata={"Software": None})


RENDERED = ("nerf", "nerf-no-encoding", "nerf-no-direction", "hash", "hash-white-background")       # the columns of renders.png


def renders(models, data, device, out, shown=(2, 9)):
    import torch
    from nerf import scene
    figure, axes = plt.subplots(len(shown) + 1, len(models) + 1, figsize=(2.25 * (len(models) + 1), 2.25 * (len(shown) + 1) + 0.2))
    for column, (name, model) in enumerate([("Ray tracer (truth)", None), *models.items()]):
        for row, view in enumerate((*shown, shown[0])):
            is_depth = row == len(shown)
            if model is None:
                image, depth = data["images"][view], np.where(np.isfinite(data["depths"][view]), data["depths"][view], scene.FAR)
            else:
                image, depth, _ = (x.cpu().numpy() for x in model.picture(torch.from_numpy(data["poses"][view]).to(device), data["images"].shape[1], data["focal"]))
            axis = axes[row, column]
            if is_depth:
                axis.imshow(depth, cmap="viridis_r", vmin=scene.NEAR + 0.3, vmax=scene.FAR - 0.6)
            else:
                axis.imshow(np.clip(image, 0, 1))
            axis.set_xticks([])
            axis.set_yticks([])
            if row == 0:
                axis.set_title(NAMES.get(name, name), fontsize=9)
            if column == 0:
                axis.set_ylabel("distance" if is_depth else f"unseen view {row + 1}", fontsize=9)
    figure.tight_layout()
    figure.savefig(out, dpi=130, metadata={"Software": None})


def turntable(model, device, out, size=120, frames=40):
    import torch
    from PIL import Image
    from nerf import scene
    focal = 0.5 * size / np.tan(np.radians(42.0) / 2)
    pictures = []
    for angle in np.linspace(0, 2 * np.pi, frames, endpoint=False):
        height = 0.45 + 0.15 * np.sin(2 * angle)                                  # the camera rises and dips as it circles
        flat = np.sqrt(1 - height ** 2)
        pose = scene.look_at(scene.RADIUS * np.array([flat * np.cos(angle), flat * np.sin(angle), height]))
        image, depth, _ = (x.cpu().numpy() for x in model.picture(torch.from_numpy(pose.astype(np.float32)).to(device), size, focal))
        shade = plt.cm.viridis_r(np.clip((depth - scene.NEAR - 0.3) / (scene.FAR - scene.NEAR - 0.9), 0, 1))[..., :3]
        pictures.append(Image.fromarray((255 * np.hstack([np.clip(image, 0, 1), shade])).astype(np.uint8)).resize((3 * size, 3 * size // 2), Image.LANCZOS))
    pictures[0].save(out, save_all=True, append_images=pictures[1:], duration=80, loop=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=pathlib.Path, default=ROOT / "docs")
    arguments = parser.parse_args()
    import evaluate
    from train import load, pick_device
    arguments.out.mkdir(exist_ok=True)
    overview(json.loads((ROOT / "results/evaluation.json").read_text()), arguments.out / "overview.png")
    device = pick_device()
    models = {r: load(ROOT / f"weights/{r}.pt", device)[0] for r in RENDERED if (ROOT / f"weights/{r}.pt").exists()}
    renders(models, evaluate.test_set(), device, arguments.out / "renders.png")
    if "hash" in models:
        turntable(models["hash"], device, arguments.out / "turntable.gif")


if __name__ == "__main__":
    main()
