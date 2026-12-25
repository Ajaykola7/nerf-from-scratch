"""Two ways to store a scene as a function from (point, viewing direction) to (density, colour).

MLPField: the original NeRF (Mildenhall et al., 2020). The point is first written as sines and cosines at doubling
frequencies, then a plain network does the rest.

HashField: multiresolution hash encoding (Mueller et al., 2022, "Instant NGP"). Small feature vectors live on the
corners of several grids of increasing resolution; a point reads the eight corners around it in every grid and
blends them. The fine grids have far more corners than the table has rows, so corners share rows by a hash.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


def frequencies(x, count):
    """(..., d) to (..., d (1 + 2 count)): x itself, then the sine and cosine of x times 1, 2, 4, ..."""
    if count == 0:
        return x
    scaled = x[..., None] * (2.0 ** torch.arange(count, device=x.device, dtype=x.dtype))
    return torch.cat([x, torch.sin(scaled).flatten(-2), torch.cos(scaled).flatten(-2)], -1)


class MLPField(nn.Module):
    def __init__(self, position_frequencies=10, direction_frequencies=4, width=128, depth=6, use_direction=True):
        super().__init__()
        self.settings = dict(position_frequencies=position_frequencies, direction_frequencies=direction_frequencies, width=width, depth=depth, use_direction=use_direction)
        self.position_frequencies, self.direction_frequencies, self.use_direction = position_frequencies, direction_frequencies, use_direction
        inside = 3 * (1 + 2 * position_frequencies)
        self.skip = depth // 2                                                  # the input is fed in again half way up
        self.layers = nn.ModuleList(nn.Linear(inside if i == 0 else width + (inside if i == self.skip else 0), width) for i in range(depth))
        self.density, self.feature = nn.Linear(width, 1), nn.Linear(width, width)
        looking = 3 * (1 + 2 * direction_frequencies) if use_direction else 0
        self.colour = nn.Sequential(nn.Linear(width + looking, width // 2), nn.ReLU(), nn.Linear(width // 2, 3))

    def forward(self, points, directions):
        """points, directions (n, 3). Returns density (n,), zero or more, and colour (n, 3) in 0 to 1."""
        encoded = frequencies(points, self.position_frequencies)
        x = encoded
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(torch.cat([x, encoded], -1) if i == self.skip else x))
        density = F.softplus(self.density(x)[..., 0] - 1.0)                    # density does not depend on the viewing direction
        feature = self.feature(x)
        if self.use_direction:
            feature = torch.cat([feature, frequencies(directions, self.direction_frequencies)], -1)
        return density, torch.sigmoid(self.colour(feature))


CORNERS = [(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)]
PRIMES = (1, 2654435761, 805459861)


class HashField(nn.Module):
    def __init__(self, levels=12, table=2 ** 16, features=2, coarsest=16, finest=512, bound=2.0, width=64, direction_frequencies=4, use_direction=True):
        super().__init__()
        self.settings = dict(levels=levels, table=table, features=features, coarsest=coarsest, finest=finest, bound=bound, width=width,
                             direction_frequencies=direction_frequencies, use_direction=use_direction)
        self.table, self.bound, self.direction_frequencies, self.use_direction = table, bound, direction_frequencies, use_direction
        growth = math.exp((math.log(finest) - math.log(coarsest)) / max(1, levels - 1))
        resolutions = [int(coarsest * growth ** level + 1e-6) for level in range(levels)]
        self.register_buffer("resolutions", torch.tensor(resolutions))
        self.register_buffer("direct", torch.tensor([(r + 1) ** 3 <= table for r in resolutions]))       # room for every corner: no hashing
        self.register_buffer("corners", torch.tensor(CORNERS))
        self.tables = nn.Parameter(torch.empty(levels * table, features).uniform_(-1e-4, 1e-4))
        self.trunk = nn.Sequential(nn.Linear(levels * features, width), nn.ReLU(), nn.Linear(width, 16))
        looking = 3 * (1 + 2 * direction_frequencies) if use_direction else 0
        self.colour = nn.Sequential(nn.Linear(15 + looking, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(), nn.Linear(width, 3))

    def rows(self, corner):
        """Integer grid corners (..., levels, 3) to rows of the table (..., levels)."""
        x, y, z = corner.unbind(-1)
        side = self.resolutions + 1
        plain = x + side * (y + side * z)
        hashed = ((x * PRIMES[0]) ^ (y * PRIMES[1]) ^ (z * PRIMES[2])) % self.table
        offset = torch.arange(len(self.resolutions), device=corner.device) * self.table
        return torch.where(self.direct, plain, hashed) + offset

    def encode(self, points):
        """(n, 3) to (n, levels x features): the eight surrounding corners of every grid, blended by distance."""
        x = ((points / self.bound + 1) / 2).clamp(0, 1)
        position = x[:, None, :] * self.resolutions[None, :, None]              # (n, levels, 3) in grid cells
        base = position.floor().clamp(max=(self.resolutions - 1)[None, :, None].to(position.dtype))
        part = position - base
        base, out = base.long(), 0
        for corner in self.corners:
            weight = torch.where(corner.bool(), part, 1 - part).prod(-1)       # (n, levels)
            out = out + weight[..., None] * F.embedding(self.rows(base + corner), self.tables)
        return out.flatten(1)

    def forward(self, points, directions):
        hidden = self.trunk(self.encode(points))
        inside = (points.abs() <= self.bound).all(-1)
        density = F.softplus(hidden[..., 0] - 1.0) * inside
        feature = hidden[..., 1:]
        if self.use_direction:
            feature = torch.cat([feature, frequencies(directions, self.direction_frequencies)], -1)
        return density, torch.sigmoid(self.colour(feature))


def build(kind, **settings):
    return (HashField if kind == "hash" else MLPField)(**settings)
