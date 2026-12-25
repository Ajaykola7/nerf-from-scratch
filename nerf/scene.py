"""The scene and its ground truth: a small ray tracer written with numpy.

A checkered floor tile, a glossy red ball, a striped ball, a blue box and two thin posts, lit by one distant light
with hard shadows, on a white background. Because the scene is a formula, every training photo comes with its exact
depth, and new views can be rendered to check the learned model against.
"""

from __future__ import annotations

import numpy as np

LIGHT = np.array([0.45, -0.35, 0.82]) / np.linalg.norm([0.45, -0.35, 0.82])
AMBIENT, NEAR, FAR, RADIUS = 0.35, 2.0, 6.0, 4.0
FLOOR = 1.3                                   # half the side of the floor tile
SPHERES = (((-0.55, -0.35, 0.45), 0.45, "glossy"), ((0.6, 0.55, 0.32), 0.32, "striped"),
           ((0.95, -0.85, 0.87), 0.07, "post"), ((-0.9, 0.9, 1.07), 0.07, "post"))
BOX = ((0.15, -0.95, 0.0), (0.7, -0.4, 0.5))
POSTS = (((0.95, -0.85), 0.035, 0.87), ((-0.9, 0.9), 0.035, 1.07))            # centre, radius, height


def _sphere(o, d, centre, radius):
    oc = o - centre
    b = (oc * d).sum(-1)
    disc = b * b - ((oc * oc).sum(-1) - radius * radius)
    t = -b - np.sqrt(np.maximum(disc, 0))
    return np.where((disc > 0) & (t > 1e-4), t, np.inf)


def _floor(o, d):
    with np.errstate(divide="ignore", invalid="ignore"):                       # a ray level with the floor never reaches it
        t = -o[:, 2] / d[:, 2]
        p = o[:, :2] + t[:, None] * d[:, :2]
    return np.where((t > 1e-4) & (np.abs(p) < FLOOR).all(-1), t, np.inf)


def _box(o, d, low, high):
    with np.errstate(divide="ignore", invalid="ignore"):
        a, b = (low - o) / d, (high - o) / d
    a, b = np.where(np.isnan(a), -np.inf, a), np.where(np.isnan(b), np.inf, b)
    enter, leave = np.minimum(a, b).max(-1), np.maximum(a, b).min(-1)
    return np.where((enter < leave) & (enter > 1e-4), enter, np.inf)


def _post(o, d, centre, radius, height):
    oc = o[:, :2] - centre
    a = (d[:, :2] ** 2).sum(-1)
    b = (oc * d[:, :2]).sum(-1)
    disc = b * b - a * ((oc * oc).sum(-1) - radius * radius)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (-b - np.sqrt(np.maximum(disc, 0))) / a
    z = o[:, 2] + t * d[:, 2]
    return np.where((disc > 0) & (a > 1e-12) & (t > 1e-4) & (z > 0) & (z < height), t, np.inf)


def _hits(o, d):
    """Distance along each ray to every object: (objects, rays), inf where missed."""
    return np.stack([_floor(o, d), _box(o, d, np.array(BOX[0]), np.array(BOX[1]))]
                    + [_sphere(o, d, np.array(c), r) for c, r, _ in SPHERES]
                    + [_post(o, d, np.array(c), r, h) for c, r, h in POSTS])


def trace(origins, directions):
    """Colour (n, 3) in 0 to 1 and distance (n,) along each ray (inf where the ray leaves the scene).
    directions must have length one."""
    o, d = np.asarray(origins, float), np.asarray(directions, float)
    t_all = _hits(o, d)
    which, t = t_all.argmin(0), t_all.min(0)
    hit = np.isfinite(t)
    p = o + np.where(hit, t, 0)[:, None] * d
    normal, albedo, shine = np.zeros_like(p), np.ones_like(p), np.zeros(len(p))
    on = which == 0                                                              # the floor: a checkerboard
    normal[on] = (0, 0, 1)
    dark = (np.floor(p[:, 0] / 0.325) + np.floor(p[:, 1] / 0.325)) % 2 == 0
    albedo[on] = np.where(dark[on, None], (0.25, 0.27, 0.3), (0.9, 0.9, 0.86))
    on = which == 1                                                              # the box: the face it was hit on
    centre, half = (np.array(BOX[0]) + BOX[1]) / 2, (np.array(BOX[1]) - BOX[0]) / 2
    rel = (p - centre) / half
    face = np.abs(rel).argmax(-1)
    box_normal = np.zeros_like(p)
    box_normal[np.arange(len(p)), face] = np.sign(rel[np.arange(len(p)), face])
    normal[on], albedo[on] = box_normal[on], (0.2, 0.4, 0.85)
    for k, (c, r, kind) in enumerate(SPHERES):
        on = which == 2 + k
        normal[on] = (p[on] - c) / r
        if kind == "glossy":
            albedo[on], shine[on] = (0.85, 0.12, 0.1), 0.9
        elif kind == "striped":                                                  # thin stripes: fine detail to learn
            stripe = np.floor((p[on, 2] + 0.3 * p[on, 0]) / 0.055) % 2 == 0
            albedo[on] = np.where(stripe[:, None], (0.95, 0.8, 0.15), (0.15, 0.5, 0.3))
        else:
            albedo[on] = (0.9, 0.55, 0.1)
    for k, (c, r, _) in enumerate(POSTS):
        on = which == 2 + len(SPHERES) + k
        normal[on, :2], albedo[on] = (p[on, :2] - c) / r, (0.35, 0.35, 0.38)
    lit = ~np.isfinite(_hits(p + 1e-3 * normal, np.broadcast_to(LIGHT, p.shape))).any(0)       # nothing between it and the light
    diffuse = np.clip(normal @ LIGHT, 0, None) * lit
    mirror = 2 * (normal @ LIGHT)[:, None] * normal - LIGHT
    highlight = shine * lit * np.clip(-(mirror * d).sum(-1), 0, None) ** 40                    # depends on where you look from
    colour = albedo * (AMBIENT + (1 - AMBIENT) * diffuse)[:, None] + highlight[:, None]
    return np.where(hit[:, None], np.clip(colour, 0, 1), 1.0), t


def look_at(position, target=(0, 0, 0.35)):
    """Camera-to-world (4, 4): x right, y down, z forward."""
    position = np.asarray(position, float)
    forward = np.asarray(target, float) - position
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, (0, 0, 1.0))
    right /= np.linalg.norm(right)
    pose = np.eye(4)
    pose[:3, 0], pose[:3, 1], pose[:3, 2], pose[:3, 3] = right, np.cross(forward, right), forward, position
    return pose


def camera_rays(pose, size, focal, offsets=((0.5, 0.5),)):
    """Origins and unit directions (len(offsets), size, size, 3) through each pixel at the given sub-pixel offsets."""
    col, row = np.meshgrid(np.arange(size), np.arange(size))
    out = []
    for dx, dy in offsets:
        d = np.stack([(col + dx - size / 2) / focal, (row + dy - size / 2) / focal, np.ones((size, size))], -1)
        d = d @ pose[:3, :3].T
        out.append(d / np.linalg.norm(d, axis=-1, keepdims=True))
    return np.broadcast_to(pose[:3, 3], (len(offsets), size, size, 3)), np.stack(out)


def photograph(pose, size, focal, supersample=3):
    """(image (size, size, 3), depth (size, size), cover (size, size)): colours averaged over supersample^2 rays per
    pixel, in front of a white background; depth is the distance along the ray through the pixel's centre (inf for
    background); cover is the share of the pixel's rays that hit something."""
    steps = (np.arange(supersample) + 0.5) / supersample
    origins, directions = camera_rays(pose, size, focal, [(dx, dy) for dx in steps for dy in steps])
    colour, reached = trace(origins.reshape(-1, 3), directions.reshape(-1, 3))
    origins, directions = camera_rays(pose, size, focal)
    _, depth = trace(origins.reshape(-1, 3), directions.reshape(-1, 3))
    return colour.reshape(-1, size, size, 3).mean(0), depth.reshape(size, size), np.isfinite(reached).reshape(-1, size, size).mean(0)


def on_background(image, cover, colour):
    """A photograph taken in front of white, as it would be in front of `colour`. image (..., 3) and cover (..., 1) as
    photograph returns them; numpy arrays or torch tensors."""
    return image + (1 - cover) * (colour - 1)


def viewpoints(count, seed):
    """Camera positions spread over the upper part of a sphere around the scene (a golden-angle spiral, jittered)."""
    rng = np.random.default_rng(seed)
    k = np.arange(count) + 0.5
    height = 0.18 + 0.72 * k / count + rng.uniform(-0.02, 0.02, count)              # sine of the elevation: 10 to 64 degrees
    angle = k * np.pi * (3 - 5 ** 0.5) + rng.uniform(0, 2 * np.pi)
    flat = np.sqrt(1 - height ** 2)
    return RADIUS * np.stack([flat * np.cos(angle), flat * np.sin(angle), height], 1)


def dataset(views, size=100, seed=0, field_of_view=42.0):
    """`views` photographs: {"images" (v, s, s, 3) float32, "depths" (v, s, s), "covers" (v, s, s), "poses" (v, 4, 4),
    "focal"}. See photograph."""
    focal = 0.5 * size / np.tan(np.radians(field_of_view) / 2)
    poses = np.stack([look_at(p) for p in viewpoints(views, seed)])
    shots = [photograph(pose, size, focal) for pose in poses]
    return {"images": np.stack([s[0] for s in shots]).astype(np.float32), "depths": np.stack([s[1] for s in shots]).astype(np.float32),
            "covers": np.stack([s[2] for s in shots]).astype(np.float32), "poses": poses.astype(np.float32), "focal": float(focal)}


def objects(origins, directions):
    """Which object each ray hits first: -1 background, 0 floor, 1 box, 2 glossy ball, 3 striped ball, 4 and up posts."""
    t = _hits(np.asarray(origins, float), np.asarray(directions, float))
    return np.where(np.isfinite(t.min(0)), t.argmin(0), -1)
