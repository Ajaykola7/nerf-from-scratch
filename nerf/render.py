"""Volume rendering: turn densities and colours along a ray into one pixel, and choose where to sample the ray."""

from __future__ import annotations

import torch


def rays(poses, size, focal):
    """Camera-to-world poses (v, 4, 4) to origins and unit directions (v, size, size, 3), through pixel centres."""
    at = torch.arange(size, dtype=torch.float32, device=poses.device) + 0.5 - size / 2
    row, col = torch.meshgrid(at, at, indexing="ij")
    d = torch.stack([col / focal, row / focal, torch.ones_like(col)], -1)
    d = torch.einsum("vij,hwj->vhwi", poses[:, :3, :3], d)
    return poses[:, None, None, :3, 3].expand_as(d), d / d.norm(dim=-1, keepdim=True)


def stratified(near, far, count, rays_count, device, generator=None, jitter=True):
    """`count` distances along each ray, one in each equal slice of near to far. (rays, count), increasing."""
    edges = torch.linspace(near, far, count + 1, device=device)
    where = torch.rand(rays_count, count, generator=generator).to(device) if jitter else torch.full((rays_count, count), 0.5, device=device)
    return edges[:-1] + (edges[1:] - edges[:-1]) * where


def composite(density, colour, t, far, background=1.0):
    """Densities (n, s) and colours (n, s, 3) at distances t (n, s) to what the ray sees.

    Sample i stands for the stretch from t[i] to t[i + 1] (the last one to `far`). It stops a share
    1 - exp(-density x length) of the light that reaches it. Whatever gets through everything sees the background:
    white, or the colours given (n, 3).
    Returns colour (n, 3), expected distance (n,) (background counted as `far`), weights (n, s)."""
    length = torch.cat([t[:, 1:], torch.full_like(t[:, :1], far)], 1) - t
    blocked = density * length.clamp(min=0)
    reaching = torch.exp(-(torch.cumsum(blocked, 1) - blocked))                  # the share of light that gets as far as sample i
    weights = reaching * (1 - torch.exp(-blocked))
    through = 1 - weights.sum(1)
    return (weights[..., None] * colour).sum(1) + through[:, None] * background, (weights * t).sum(1) + through * far, weights


def resample(edges, weights, count, generator=None, jitter=True):
    """Draw `count` new distances per ray where the weights are large (inverse transform sampling).
    edges (n, m + 1) bound m intervals with the given weights (n, m). Returns (n, count), increasing."""
    weights = weights + 1e-5
    cdf = torch.cumsum(weights / weights.sum(1, keepdim=True), 1)
    cdf = torch.cat([torch.zeros_like(cdf[:, :1]), cdf], 1)                      # (n, m + 1)
    if jitter:
        u = torch.rand(len(edges), count, generator=generator).to(edges.device).sort(1).values
    else:
        u = ((torch.arange(count, device=edges.device) + 0.5) / count).expand(len(edges), count)
    u = u.clamp(max=1 - 1e-6).contiguous()
    interval = (u[:, :, None] >= cdf[:, None, 1:]).sum(-1).clamp(max=weights.shape[1] - 1)      # which interval each u falls in
    low, high = cdf.gather(1, interval), cdf.gather(1, interval + 1)
    part = (u - low) / (high - low).clamp(min=1e-8)
    left, right = edges.gather(1, interval), edges.gather(1, interval + 1)
    return left + part * (right - left)


def widen(weights):
    """Give each sample half the larger weight of each side's pair, as mip-NeRF does (Barron et al., 2021). A surface
    that lies between two coarse samples puts all its weight on the far one; without this the second pass would
    look only around that sample and could miss the surface itself."""
    padded = torch.cat([weights[:, :1], weights, weights[:, -1:]], 1)
    larger = torch.maximum(padded[:, :-1], padded[:, 1:])
    return 0.5 * (larger[:, :-1] + larger[:, 1:])


def render(coarse, fine, origins, directions, near, far, coarse_samples=48, fine_samples=96, hierarchical=True, generator=None, jitter=True,
           background=1.0):
    """Render rays (n, 3). Returns {"rgb", "depth", "opacity"} and, when a separate coarse network was used,
    "rgb_coarse". opacity is the share of the ray's light that the scene stops; the rest sees `background`.

    hierarchical: a first pass over evenly spread samples finds where the ray meets something; the second pass adds
    samples there (see widen) and renders all of them with `fine`. Without it, `fine` renders coarse + fine evenly
    spread samples.
    If coarse and fine are the same network, the first pass is only a guide and is not trained on."""
    def run(field, t):
        points = origins[:, None] + t[..., None] * directions[:, None]
        density, colour = field(points.reshape(-1, 3), directions[:, None].expand_as(points).reshape(-1, 3))
        return composite(density.view(t.shape), colour.view(*t.shape, 3), t, far, background)

    n, out = len(origins), {}
    if not hierarchical:
        out["rgb"], out["depth"], weights = run(fine, stratified(near, far, coarse_samples + fine_samples, n, origins.device, generator, jitter))
        out["opacity"] = weights.sum(1)
        return out
    t = stratified(near, far, coarse_samples, n, origins.device, generator, jitter)
    if coarse is fine:
        with torch.no_grad():
            weights = run(coarse, t)[2]
    else:
        out["rgb_coarse"], _, weights = run(coarse, t)
    middle = 0.5 * (t[:, 1:] + t[:, :-1])
    extra = resample(middle, widen(weights.detach())[:, 1:-1], fine_samples, generator, jitter)
    out["rgb"], out["depth"], weights = run(fine, torch.cat([t, extra], 1).sort(1).values)
    out["opacity"] = weights.sum(1)
    return out


def psnr(a, b):
    return float(-10 * torch.log10(((a - b) ** 2).mean()))


def ssim(a, b, window=7):
    """Structural similarity (Wang et al., 2004) of images (n, 3, h, w) in 0 to 1, with a uniform window."""
    pool = lambda x: torch.nn.functional.avg_pool2d(x, window, 1)                # noqa: E731
    ma, mb = pool(a), pool(b)
    va, vb, cov = pool(a * a) - ma * ma, pool(b * b) - mb * mb, pool(a * b) - ma * mb
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return float((((2 * ma * mb + c1) * (2 * cov + c2)) / ((ma * ma + mb * mb + c1) * (va + vb + c2))).mean())
