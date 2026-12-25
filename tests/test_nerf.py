import pathlib
import tempfile
import unittest

import numpy as np
import torch

import evaluate
import train
from nerf import fields, render, scene


def one(origin, direction):
    d = np.asarray(direction, float)
    colour, t = scene.trace(np.array([origin], float), np.array([d / np.linalg.norm(d)]))
    return colour[0], t[0]


class Scene(unittest.TestCase):
    def test_floor_ball_and_background(self):
        colour, t = one((0.4, 0.1, 3.0), (0, 0, -1))                                  # straight down on a lit, pale floor square
        self.assertAlmostEqual(t, 3.0)
        lit = scene.AMBIENT + (1 - scene.AMBIENT) * scene.LIGHT[2]
        np.testing.assert_allclose(colour, np.array([0.9, 0.9, 0.86]) * lit, atol=1e-6)
        colour, t = one((-0.55, -0.35, 4.0), (0, 0, -1))                              # down onto the top of the glossy ball
        self.assertAlmostEqual(t, 4.0 - 0.9)
        self.assertGreater(colour[0], 2 * colour[1])                                  # red
        colour, t = one((0, 0, 3.0), (0, 0, 1))                                       # up into nothing
        self.assertTrue(np.isinf(t) and np.all(colour == 1.0))
        colour, t = one((3.0, 3.0, 3.0), (0, 0, -1))                                  # beside the floor tile
        self.assertTrue(np.isinf(t))

    def test_box_and_post(self):
        colour, t = one((0.4, -3.0, 0.25), (0, 1, 0))                                 # at the box's front face
        self.assertAlmostEqual(t, 3.0 - 0.95)
        self.assertGreater(colour[2], colour[0])                                      # blue
        _, t = one((0.95, -3.0, 0.4), (0, 1, 0))                                      # at a post
        self.assertAlmostEqual(t, (3.0 - 0.85) - 0.035)
        _, over = one((0.95, -3.0, 1.2), (0, 1, 0))                                   # above the post and its ball
        self.assertTrue(np.isinf(over))

    def test_shadows_fall_away_from_the_light(self):
        foot = np.array([-0.55, -0.35, 0.45]) - 0.45 * scene.LIGHT / scene.LIGHT[2]   # where the shadow of the ball's centre lands
        away = -scene.LIGHT[:2] / np.linalg.norm(scene.LIGHT[:2])
        spot = foot[:2] + 0.3 * away                                                  # still in the shadow, but no longer under the ball
        shaded, t = one((spot[0], spot[1], 3.0), (0, 0, -1))
        self.assertAlmostEqual(t, 3.0)
        open_floor, _ = one((0.4, 0.1, 3.0), (0, 0, -1))
        self.assertLess(shaded.max(), 0.5 * open_floor.max())
        self.assertTrue(any(np.allclose(shaded, scene.AMBIENT * np.array(c), atol=1e-6) for c in ((0.25, 0.27, 0.3), (0.9, 0.9, 0.86))))

    def test_the_highlight_depends_on_the_viewpoint(self):
        centre, normal = np.array([-0.55, -0.35, 0.45]), scene.LIGHT                   # the point of the ball that faces the light
        point = centre + 0.45 * normal
        along, _ = one(point + 2 * scene.LIGHT, -scene.LIGHT)                         # looking down the light's direction: full highlight
        side = np.cross(scene.LIGHT, (0, 0, 1.0))
        slanted = scene.LIGHT + 0.8 * side / np.linalg.norm(side)
        aside, t = one(point + 2 * slanted / np.linalg.norm(slanted), -slanted)
        self.assertAlmostEqual(t, 2.0, places=5)
        self.assertGreater(along[1] - aside[1], 0.3)                                  # same point, different colour

    def test_cameras(self):
        pose = scene.look_at((3.0, 1.0, 2.0))
        np.testing.assert_allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-12)
        self.assertAlmostEqual(np.linalg.det(pose[:3, :3]), 1.0)
        origins, directions = scene.camera_rays(pose, 4, 5.0, [(0.0, 0.0)])            # the corner shared by the four middle pixels
        toward = np.array([0, 0, 0.35]) - (3.0, 1.0, 2.0)
        np.testing.assert_allclose(directions[0, 2, 2], toward / np.linalg.norm(toward), atol=1e-12)
        centred = scene.camera_rays(pose, 4, 5.0)[1][0]
        self.assertGreater(centred[0, 2, 2], centred[3, 2, 2])                        # lower rows of the picture look further down
        self.assertGreater(centred[1, 3] @ pose[:3, 0], centred[1, 0] @ pose[:3, 0])  # later columns look further right
        points = scene.viewpoints(40, 0)
        np.testing.assert_allclose(np.linalg.norm(points, axis=1), scene.RADIUS)
        self.assertTrue(points[:, 2].min() > 0.5 and len(np.unique(np.round(np.arctan2(points[:, 1], points[:, 0]), 1))) > 25)

    def test_dataset(self):
        a, b = scene.dataset(3, 24, seed=0), scene.dataset(3, 24, seed=0)
        self.assertEqual((a["images"].shape, a["depths"].shape, a["covers"].shape, a["poses"].shape), ((3, 24, 24, 3), (3, 24, 24), (3, 24, 24), (3, 4, 4)))
        self.assertEqual({a[k].dtype for k in ("images", "depths", "covers", "poses")}, {np.dtype(np.float32)})
        self.assertTrue(np.array_equal(a["images"], b["images"]))
        self.assertFalse(np.array_equal(a["images"], scene.dataset(3, 24, seed=1)["images"]))
        seen = np.isfinite(a["depths"])
        self.assertTrue(0.2 < seen.mean() < 0.8 and a["depths"][seen].min() > scene.NEAR and a["depths"][seen].max() < scene.FAR)
        background = a["images"][~seen].mean(-1)                                      # white, but for the blur at the edges of things
        self.assertTrue(np.median(background) == 1.0 and background.mean() > 0.97)
        which = evaluate.test_set(24, 2)["objects"]
        self.assertTrue(set(np.unique(which)) >= {-1, 0, 1, 2, 3})

    def test_cover_lets_the_background_be_changed(self):
        pose, size, focal = scene.look_at((2.5, -2.5, 1.8)), 16, 20.0
        image, depth, cover = scene.photograph(pose, size, focal)
        self.assertTrue(np.all((cover >= 0) & (cover <= 1)) and np.all(cover[np.isfinite(depth)] > 0))
        self.assertTrue(np.any(cover == 0) and np.any(cover == 1) and np.any((cover > 0) & (cover < 1)))       # sky, scene, and edges between
        np.testing.assert_array_equal(image[cover == 0], 1.0)
        steps = (np.arange(3) + 0.5) / 3                                               # the same picture taken in front of green
        origins, directions = scene.camera_rays(pose, size, focal, [(dx, dy) for dx in steps for dy in steps])
        colour, reached = scene.trace(origins.reshape(-1, 3), directions.reshape(-1, 3))
        green = np.array([0.1, 0.7, 0.2])
        on_green = np.where(np.isfinite(reached)[:, None], colour, green).reshape(-1, size, size, 3).mean(0)
        np.testing.assert_allclose(scene.on_background(image, cover[..., None], green), on_green, atol=1e-12)
        as_tensors = scene.on_background(torch.from_numpy(image), torch.from_numpy(cover)[..., None], torch.from_numpy(green))
        np.testing.assert_allclose(as_tensors.numpy(), on_green, atol=1e-12)


class Rendering(unittest.TestCase):
    def test_rays_match_the_ray_tracer(self):
        pose = scene.look_at((2.0, -3.0, 1.5))
        origins, directions = render.rays(torch.tensor(pose[None], dtype=torch.float32), 6, 7.0)
        expected_o, expected_d = scene.camera_rays(pose, 6, 7.0)
        np.testing.assert_allclose(directions.numpy(), expected_d, atol=1e-6)
        np.testing.assert_allclose(origins.numpy(), expected_o, atol=1e-6)

    def test_stratified(self):
        t = render.stratified(2.0, 6.0, 8, 500, "cpu", torch.Generator().manual_seed(0))
        edges = torch.linspace(2, 6, 9)
        self.assertTrue(torch.all(t >= edges[:-1]) and torch.all(t <= edges[1:]))
        self.assertGreater(t[:, 0].std(), 0.1)
        torch.testing.assert_close(render.stratified(2.0, 6.0, 4, 2, "cpu", jitter=False), torch.tensor([[2.5, 3.5, 4.5, 5.5]] * 2))

    def test_compositing_by_hand(self):
        t = torch.tensor([[2.0, 3.0, 4.0]])
        red, green = torch.tensor([1.0, 0, 0]), torch.tensor([0, 1.0, 0])
        colour = torch.stack([red, green, green])[None]
        rgb, depth, weights = render.composite(torch.tensor([[0.0, 1e4, 0.0]]), colour, t, 6.0)       # a wall at 3
        torch.testing.assert_close(rgb, green[None])
        self.assertAlmostEqual(depth.item(), 3.0, places=5)
        rgb, depth, weights = render.composite(torch.zeros(1, 3), colour, t, 6.0)                      # nothing: white, far
        torch.testing.assert_close(rgb, torch.ones(1, 3))
        self.assertAlmostEqual(depth.item(), 6.0, places=5)
        half = float(np.log(2))                                                                       # each unit stops half the light
        rgb, depth, weights = render.composite(torch.tensor([[half, half, 0.0]]), colour, t, 6.0)
        torch.testing.assert_close(weights, torch.tensor([[0.5, 0.25, 0.0]]), atol=1e-6, rtol=0)
        torch.testing.assert_close(rgb, torch.tensor([[0.5 + 0.25, 0.25 + 0.25, 0.25]]), atol=1e-6, rtol=0)
        self.assertAlmostEqual(depth.item(), 0.5 * 2 + 0.25 * 3 + 0.25 * 6, places=5)
        blue = torch.tensor([[0.0, 0.0, 1.0]])                                                         # the quarter that gets through sees blue
        torch.testing.assert_close(render.composite(torch.tensor([[half, half, 0.0]]), colour, t, 6.0, blue)[0], torch.tensor([[0.5, 0.25, 0.25]]), atol=1e-6, rtol=0)

    def test_white_cannot_tell_a_solid_surface_from_a_see_through_one(self):
        t, far = torch.tensor([[3.0]]), 6.0
        solid = lambda behind: render.composite(torch.tensor([[1e4]]), torch.full((1, 1, 3), 0.8), t, far, behind)                      # noqa: E731
        thin = lambda behind: render.composite(torch.tensor([[float(np.log(2)) / 3]]), torch.full((1, 1, 3), 0.6), t, far, behind)      # noqa: E731  stops half
        torch.testing.assert_close(solid(1.0)[0], thin(1.0)[0], atol=1e-6, rtol=0)                     # the same picture in front of white
        self.assertAlmostEqual(thin(1.0)[1].item() - solid(1.0)[1].item(), 1.5, places=4)              # at different distances
        black = torch.zeros(1, 3)
        self.assertGreater((solid(black)[0] - thin(black)[0]).abs().min().item(), 0.4)                 # another background gives it away

    def test_resampling_goes_where_the_weight_is(self):
        edges = torch.linspace(2, 6, 9)[None].repeat(3, 1)
        weights = torch.zeros(3, 8)
        weights[:, 5] = 1.0                                                           # everything between 4.5 and 5.0
        drawn = render.resample(edges, weights, 200, torch.Generator().manual_seed(0))
        self.assertTrue(torch.all(drawn[:, 1:] >= drawn[:, :-1]))
        self.assertGreater(((drawn > 4.5) & (drawn < 5.0)).float().mean(), 0.97)
        even = render.resample(edges, torch.ones(3, 8), 4, jitter=False)
        torch.testing.assert_close(even, torch.tensor([[2.5, 3.5, 4.5, 5.5]] * 3), atol=1e-4, rtol=0)
        split = render.resample(edges, torch.tensor([[3.0, 0, 0, 0, 0, 0, 0, 1.0]] * 3), 4000, torch.Generator().manual_seed(0))
        self.assertAlmostEqual((split < 2.5).float().mean().item(), 0.75, delta=0.03)

    def test_a_known_field_renders_its_surface(self):
        """A field that is solid inside a ball of radius 1 at the origin: rays must stop on its surface."""
        def ball(points, directions):
            inside = points.norm(dim=-1) < 1.0
            return inside.float() * 500.0, torch.tensor([0.2, 0.4, 0.6]).expand(len(points), 3)
        origins = torch.tensor([[0.0, 0.0, 4.0], [0.6, 0.0, 4.0], [3.0, 0.0, 4.0]])
        directions = torch.tensor([[0.0, 0.0, -1.0]] * 3)
        for hierarchical, tolerance in ((True, 0.03), (False, 0.04)):
            out = render.render(ball, ball, origins, directions, 2.0, 6.0, 48, 96, hierarchical, jitter=False)
            torch.testing.assert_close(out["depth"], torch.tensor([3.0, 4.0 - 0.8, 6.0]), atol=tolerance, rtol=0)
            torch.testing.assert_close(out["rgb"][:2], torch.tensor([[0.2, 0.4, 0.6]] * 2), atol=1e-3, rtol=0)
            torch.testing.assert_close(out["rgb"][2], torch.ones(3))
            torch.testing.assert_close(out["opacity"], torch.tensor([1.0, 1.0, 0.0]), atol=1e-4, rtol=0)

    def test_opacity_is_the_light_stopped_along_the_whole_ray(self):
        def fog(points, directions):                                                  # thin and even everywhere
            return torch.full((len(points),), 0.2), torch.zeros(len(points), 3)
        origins, directions = torch.tensor([[0.0, 0.0, 4.0]]), torch.tensor([[0.0, 0.0, -1.0]])
        for hierarchical in (True, False):
            out = render.render(fog, fog, origins, directions, 2.0, 6.0, 48, 96, hierarchical, jitter=False)
            first = 2.0 + 0.5 * 4.0 / (48 if hierarchical else 144)                    # the fog is counted from the first sample to the far end
            self.assertAlmostEqual(out["opacity"].item(), 1 - float(np.exp(-0.2 * (6.0 - first))), places=4)
            self.assertAlmostEqual(out["rgb"].mean().item(), 1 - out["opacity"].item(), places=5)   # black fog in front of white

    def test_the_second_pass_beats_the_same_number_of_even_samples(self):
        def ball(points, directions):
            return (points.norm(dim=-1) < 1.0).float() * 500.0, torch.zeros(len(points), 3)
        g = torch.Generator().manual_seed(0)
        origins = torch.cat([torch.rand(200, 2, generator=g) * 1.2 - 0.6, torch.full((200, 1), 4.0)], 1)
        directions = torch.tensor([[0.0, 0.0, -1.0]]).expand(200, 3)
        truth = 4.0 - torch.sqrt(1 - (origins[:, :2] ** 2).sum(1))
        error = lambda guided: (render.render(ball, ball, origins, directions, 2.0, 6.0, 12, 36, guided, jitter=False)["depth"] - truth).abs().mean().item()   # noqa: E731
        self.assertLess(error(True), 0.5 * error(False))

    def test_widening(self):
        torch.testing.assert_close(render.widen(torch.tensor([[0.0, 0, 1.0, 0, 0, 0.2]])), torch.tensor([[0.0, 0.5, 1.0, 0.5, 0.1, 0.2]]))

    def test_quality_measures(self):
        a = torch.rand(2, 3, 20, 20, generator=torch.Generator().manual_seed(0))
        self.assertAlmostEqual(render.psnr(a, a + 0.1), 20.0, places=4)
        self.assertAlmostEqual(render.ssim(a, a), 1.0, places=5)
        noisy = (a + 0.3 * torch.randn(a.shape, generator=torch.Generator().manual_seed(1))).clamp(0, 1)
        self.assertLess(render.ssim(a, noisy), 0.8)
        self.assertGreater(render.ssim(a, (a + 0.02).clamp(0, 1)), render.ssim(a, noisy))


class Fields(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def test_frequencies(self):
        x = torch.tensor([[0.5, -1.0, 2.0]])
        out = fields.frequencies(x, 3)
        self.assertEqual(out.shape, (1, 21))
        torch.testing.assert_close(out[0, :3], x[0])
        torch.testing.assert_close(out[0, 3:6], torch.sin(x[0, 0] * torch.tensor([1.0, 2.0, 4.0])))
        torch.testing.assert_close(out[0, 12:15], torch.cos(x[0, 0] * torch.tensor([1.0, 2.0, 4.0])))
        self.assertIs(fields.frequencies(x, 0), x)

    def test_outputs(self):
        points, directions = torch.randn(50, 3), torch.nn.functional.normalize(torch.randn(50, 3), dim=-1)
        for field in (fields.MLPField(width=32, depth=4), fields.HashField(levels=4, table=2 ** 10, finest=64)):
            density, colour = field(points, directions)
            self.assertEqual((density.shape, colour.shape), ((50,), (50, 3)))
            self.assertTrue(torch.all(density >= 0) and torch.all((colour >= 0) & (colour <= 1)))

    def test_only_colour_may_depend_on_direction(self):
        points, a, b = torch.randn(20, 3), torch.tensor([[0.0, 0, 1.0]] * 20), torch.tensor([[1.0, 0, 0]] * 20)
        for field in (fields.MLPField(width=32, depth=4), fields.HashField(levels=4, table=2 ** 10, finest=64)):
            with torch.no_grad():
                for p in field.colour.parameters():
                    p.add_(torch.randn(p.shape))
            torch.testing.assert_close(field(points, a)[0], field(points, b)[0])
            self.assertGreater((field(points, a)[1] - field(points, b)[1]).abs().max(), 1e-3)
        blind = fields.MLPField(width=32, depth=4, use_direction=False)
        torch.testing.assert_close(blind(points, a)[1], blind(points, b)[1])

    def test_hash_grid_reads_its_corners(self):
        field = fields.HashField(levels=3, table=2 ** 13, features=2, coarsest=4, finest=64, bound=2.0)
        self.assertEqual(field.resolutions.tolist(), [4, 16, 64])
        self.assertEqual(field.direct.tolist(), [True, True, False])                  # 5^3 and 17^3 corners fit in 8192 rows; 65^3 do not
        with torch.no_grad():
            field.tables.copy_(torch.randn(field.tables.shape))
        corner = torch.tensor([[1, 2, 3]])                                            # a corner of the coarsest grid
        point = (corner / 4.0 * 2 - 1) * 2.0
        row = 1 + 5 * (2 + 5 * 3)
        torch.testing.assert_close(field.encode(point)[0, :2], field.tables[row], atol=1e-5, rtol=0)
        middle = field.encode((torch.tensor([[1.5, 2.0, 3.0]]) / 4.0 * 2 - 1) * 2.0)[0, :2]       # half way to the next corner in x
        torch.testing.assert_close(middle, 0.5 * (field.tables[row] + field.tables[row + 1]), atol=1e-5, rtol=0)
        rows = field.rows(torch.tensor([[[1, 2, 3]] * 3, [[2, 2, 3]] * 3]))
        self.assertTrue(torch.all((rows >= torch.arange(3) * 8192) & (rows < (torch.arange(3) + 1) * 8192)))
        self.assertEqual(rows[0, 2].item(), ((1 * 1) ^ (2 * 2654435761) ^ (3 * 805459861)) % 8192 + 2 * 8192)
        all_corners = torch.stack(torch.meshgrid(*[torch.arange(17)] * 3, indexing="ij"), -1).reshape(-1, 1, 3).expand(-1, 3, 3)
        self.assertEqual(len(field.rows(all_corners)[:, 1].unique()), 17 ** 3)        # no two corners share a row without hashing

    def test_hash_grid_is_continuous_and_empty_outside(self):
        field = fields.HashField(levels=4, table=2 ** 10, finest=64)
        with torch.no_grad():
            field.tables.copy_(torch.randn(field.tables.shape))
        points = torch.rand(200, 3) * 3.6 - 1.8
        near = field.encode(points + 1e-5) - field.encode(points)
        self.assertLess(near.abs().max(), 0.05)
        outside = torch.tensor([[2.5, 0.0, 0.0], [0.0, -2.01, 0.0]])
        self.assertTrue(torch.all(field(outside, outside)[0] == 0))
        edge = field.encode(torch.tensor([[2.0, 2.0, 2.0], [-2.0, -2.0, -2.0]]))      # the very corners of the volume are legal
        self.assertTrue(torch.isfinite(edge).all())
        field.encode(points).sum().backward()
        self.assertGreater(field.tables.grad.abs().sum(), 0)


class Training(unittest.TestCase):
    def test_saving(self):
        directions = torch.nn.functional.normalize(torch.tensor([[0.0, 0.3, -1.0]] * 6), dim=-1)
        origins = torch.tensor([[0.0, 0.0, 4.0]] * 6) + 0.1 * torch.randn(6, 3)
        for name in ("nerf", "nerf-uniform", "hash"):
            torch.manual_seed(0)
            model = train.Model(**train.RUNS[name]).eval()
            self.assertEqual(model.coarse is not None, name == "nerf")
            self.assertEqual(model.samples, (48, 96))
            with torch.no_grad():
                out = model(origins, directions, jitter=False)
            self.assertEqual(("rgb_coarse" in out), name == "nerf")
            with tempfile.TemporaryDirectory() as folder:
                train.save(model, pathlib.Path(folder) / "m.pt")
                again = train.load(pathlib.Path(folder) / "m.pt")[0]
            with torch.no_grad():
                torch.testing.assert_close(again(origins, directions, jitter=False)["rgb"], out["rgb"])
            self.assertEqual(again.description, model.description)

    def test_every_run_can_be_built(self):
        for name, run in train.RUNS.items():
            self.assertEqual(train.VIEWS % run.get("views", train.VIEWS), 0, name)
            self.assertEqual(train.Model(**run).description["background"], "white" if name.endswith("white-background") else "random", name)

    def test_random_backgrounds_make_a_see_through_surface_solid(self):
        """A pale sheet learned as a darker one that lets half of the white through matches every photograph. fit
        still has to make it solid, because it puts another colour behind every ray."""
        class Sheet(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.description = dict(kind="hash", background="random")
                self.density, self.grey = torch.nn.Parameter(torch.tensor(float(np.log(2)))), torch.nn.Parameter(torch.tensor(0.6))

            def stopped(self):
                return 1 - torch.exp(-self.density.clamp(min=0))

            def forward(self, origins, directions, generator=None, jitter=True, background=1.0):
                return {"rgb": self.stopped() * self.grey * torch.ones(len(origins), 3) + (1 - self.stopped()) * background}

        data = scene.dataset(2, 8, seed=0)
        data["images"], data["covers"] = np.full_like(data["images"], 0.8), np.ones_like(data["covers"])
        sheet = Sheet()
        self.assertAlmostEqual(sheet(torch.zeros(4, 3), None)["rgb"].mean().item(), 0.8, places=5)     # already right in front of white
        self.assertAlmostEqual(sheet.stopped().item(), 0.5, places=5)
        train.fit(sheet, data, 1000, 64, "cpu", torch.Generator().manual_seed(0))
        self.assertGreater(sheet.stopped().item(), 0.85)
        self.assertAlmostEqual(sheet.grey.item(), 0.8, delta=0.06)

    def test_fitting_improves_new_views(self):
        torch.manual_seed(0)
        torch.set_num_threads(2)
        data, test = scene.dataset(12, 20, seed=0), evaluate.test_set(20, 3)
        model = train.Model(kind="hash", settings=dict(levels=8, table=2 ** 13, finest=128), samples=(16, 32))
        before = evaluate.score(model.eval(), test, "cpu")
        history = train.fit(model, data, 160, 256, "cpu", torch.Generator().manual_seed(0))
        after = evaluate.score(model.eval(), test, "cpu")
        self.assertGreater(history[-1][1], history[0][1] + 2.0)
        self.assertGreater(after["psnr"], before["psnr"] + 4.0)
        self.assertEqual(set(after), {"psnr", "ssim", "psnr_glossy_ball", "psnr_striped_ball", "depth_error", "depth_error_median", "depth_error_floor",
                                      "depth_error_objects", "floor_opacity", "seconds_per_picture"})
        floor, things = (test["objects"] == 0).sum(), (test["objects"] > 0).sum()                   # the two parts add up to the whole
        self.assertAlmostEqual(after["depth_error"], (floor * after["depth_error_floor"] + things * after["depth_error_objects"]) / (floor + things), places=4)
        stopped = torch.stack([model.picture(torch.from_numpy(pose), 20, test["focal"])[2] for pose in test["poses"]])
        self.assertAlmostEqual(after["floor_opacity"], stopped[torch.from_numpy(test["objects"] == 0)].mean().item(), places=5)
        image, depth, opacity = model.picture(torch.from_numpy(test["poses"][0]), 20, test["focal"])
        self.assertEqual((image.shape, depth.shape, opacity.shape), ((20, 20, 3), (20, 20), (20, 20)))
        self.assertTrue(opacity.min() >= 0 and opacity.max() <= 1 + 1e-5)


if __name__ == "__main__":
    unittest.main()
