"""Fit a radiance field to photographs of the ray-traced scene.

    python3 train.py --run nerf

Runs: nerf (the original method), nerf-no-encoding (raw coordinates into the network), nerf-no-direction (colour
cannot depend on where you look from), nerf-uniform (no second sampling pass), hash (a multiresolution hash grid),
hash-32, hash-16, hash-8 (the hash grid with fewer photographs), and nerf-white-background and hash-white-background
(trained in front of the photographs' own white background only, not a new random colour for every ray).
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import time

import torch

from nerf import fields, render, scene

ROOT = pathlib.Path(__file__).resolve().parent
VIEWS, SIZE = 64, 100
RUNS = {
    "nerf": dict(kind="mlp"),
    "nerf-no-encoding": dict(kind="mlp", settings=dict(position_frequencies=0, direction_frequencies=0)),
    "nerf-no-direction": dict(kind="mlp", settings=dict(use_direction=False)),
    "nerf-uniform": dict(kind="mlp", hierarchical=False),
    "hash": dict(kind="hash"),
    "hash-32": dict(kind="hash", views=32),
    "hash-16": dict(kind="hash", views=16),
    "hash-8": dict(kind="hash", views=8),
    "nerf-white-background": dict(kind="mlp", background="white"),
    "hash-white-background": dict(kind="hash", background="white"),
}


def pick_device():
    return "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"


class Model(torch.nn.Module):
    """The field or fields of one run, and how its rays are sampled."""

    def __init__(self, kind, settings=None, hierarchical=True, samples=(48, 96), background="random", **_):
        super().__init__()
        self.description = dict(kind=kind, settings=settings or {}, hierarchical=hierarchical, samples=list(samples), background=background)
        self.samples = tuple(samples)                                               # per ray: first pass, then added by the second
        self.fine = fields.build(kind, **(settings or {}))
        self.coarse = fields.build(kind, **(settings or {})) if kind == "mlp" and hierarchical else None     # the original NeRF trains two networks
        self.hierarchical = hierarchical

    def forward(self, origins, directions, generator=None, jitter=True, background=1.0):
        return render.render(self.coarse if self.coarse is not None else self.fine, self.fine, origins, directions, scene.NEAR, scene.FAR,
                             self.samples[0], self.samples[1], self.hierarchical, generator, jitter, background)

    @torch.no_grad()
    def picture(self, pose, size, focal, chunk=5000):
        """(image (size, size, 3), depth (size, size), opacity (size, size)) seen from a camera pose (4, 4) on the
        model's device, in front of a white background."""
        origins, directions = (x.reshape(-1, 3) for x in render.rays(pose[None], size, focal))
        parts = [self(origins[i:i + chunk], directions[i:i + chunk], jitter=False) for i in range(0, len(origins), chunk)]
        image, depth, opacity = (torch.cat([p[k] for p in parts]) for k in ("rgb", "depth", "opacity"))
        return image.view(size, size, 3).clamp(0, 1), depth.view(size, size), opacity.view(size, size)


def save(model, path, **extra):
    torch.save({"description": model.description, "state": {k: v.detach().cpu() for k, v in model.state_dict().items()}, **extra}, path)


def load(path, device="cpu"):
    stored = torch.load(path, map_location="cpu", weights_only=True)
    model = Model(**stored["description"])
    model.load_state_dict(stored["state"])
    return model.to(device).eval(), stored


def fit(model, data, steps, batch, device, generator, report=None):
    """Train on the photographs in `data` (see scene.dataset). Returns [(step, loss as PSNR on the batches)].

    Unless the model was made with background="white", every ray gets a new random background colour, in the
    photograph (which records how much of each pixel the scene covers) and in the rendering alike. In front of white
    alone, a pale surface with nothing behind it can be learned as a darker one that lets some white through: the
    photographs come out the same. In front of a random colour they do not."""
    poses = torch.from_numpy(data["poses"]).to(device)
    origins, directions = (x.reshape(-1, 3) for x in render.rays(poses, data["images"].shape[1], data["focal"]))
    colours = torch.from_numpy(data["images"]).to(device).reshape(-1, 3)
    covers = torch.from_numpy(data["covers"]).to(device).reshape(-1, 1)
    random_background = model.description["background"] == "random"
    hash_grid = model.description["kind"] == "hash"
    rate = 1e-2 if hash_grid else 1e-3
    optimiser = torch.optim.Adam(model.parameters(), rate, betas=(0.9, 0.99), eps=1e-15 if hash_grid else 1e-8)
    history, running = [], None
    model.train()
    for step in range(steps):
        for group in optimiser.param_groups:
            group["lr"] = rate * 0.1 ** (step / steps) * min(1.0, (step + 1) / 100)            # a short warm-up, then a tenfold decay
        pick = torch.randint(0, len(colours), (batch,), generator=generator).to(device)
        wanted, behind = colours[pick], 1.0
        if random_background:
            behind = torch.rand(batch, 3, generator=generator).to(device)
            wanted = scene.on_background(wanted, covers[pick], behind)
        out = model(origins[pick], directions[pick], generator, background=behind)
        loss = ((out["rgb"] - wanted) ** 2).mean()
        total = loss + ((out["rgb_coarse"] - wanted) ** 2).mean() if "rgb_coarse" in out else loss
        optimiser.zero_grad(set_to_none=True)
        total.backward()
        optimiser.step()
        running = loss.item() if running is None else 0.98 * running + 0.02 * loss.item()
        if (step + 1) % max(1, steps // 20) == 0:
            if not math.isfinite(running):
                raise RuntimeError(f"the loss is not finite at step {step + 1}")
            history.append((step + 1, -10 * math.log10(running)))
            if report:
                report(step + 1, history[-1][1])
    return history


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", choices=RUNS, required=True)
    parser.add_argument("--steps", type=int, default=None, help="default: 6000 for the networks, 4000 for the hash grid")
    parser.add_argument("--batch", type=int, default=1024, help="rays per step")
    arguments = parser.parse_args()
    run = RUNS[arguments.run]
    steps = arguments.steps or (4000 if run["kind"] == "hash" else 6000)
    device = pick_device()
    data = scene.dataset(VIEWS, SIZE, seed=0)
    keep = slice(None, None, VIEWS // run.get("views", VIEWS))                        # fewer photographs: every second, fourth or eighth
    data = {**data, **{k: data[k][keep] for k in ("images", "depths", "covers", "poses")}}
    torch.manual_seed(0)
    model = Model(**run).to(device)
    begin = time.time()
    history = fit(model, data, steps, arguments.batch, device, torch.Generator().manual_seed(0),
                  lambda step, value: print(f"{step:6d}  {value:.2f} dB on training rays  {(time.time() - begin) / 60:.1f} min", flush=True))
    for folder in ("weights", "results"):
        (ROOT / folder).mkdir(exist_ok=True)
    save(model, ROOT / f"weights/{arguments.run}.pt", run=arguments.run)
    (ROOT / f"results/training_{arguments.run}.json").write_text(json.dumps({
        "photographs": len(data["images"]), "steps": steps, "rays_per_step": arguments.batch, "minutes": (time.time() - begin) / 60,
        "parameters": sum(p.numel() for p in model.parameters()), "history": history}, indent=1) + "\n")


if __name__ == "__main__":
    main()
