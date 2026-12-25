# nerf-from-scratch

Learn a 3-D scene from photographs of it, then render it from viewpoints no photograph was taken from. Two methods
written from scratch in PyTorch: the original neural radiance field (NeRF), and a multiresolution hash grid in the
style of Instant NGP. The photographs come from a small ray tracer in this repository, so every picture has an exact
depth to check the learned geometry against, and each part of the method is switched off in turn to see what it does.

The hash grid beats the original NeRF, 31.5 dB against 29.9 dB on 16 views neither was trained on, and trains in 8
minutes against 14. The sines and cosines are the one part NeRF cannot do without; the viewing direction and the
second sampling pass add less than 1 dB each in this scene. Trained in front of a white background only, both models
rendered pictures as good as before of a floor that let 14% to 27% of the light through, which only the measured
distances showed.

![A flight around the scene: the hash-grid model's rendering on the left and its distances on the right, near
in yellow and far in purple](docs/turntable.gif)

## Results

![Picture quality and training time of every run, quality on the two balls, the error of the rendered distances,
and the hash grid with fewer photographs](docs/overview.png)

![Two views no run was trained on, and the distances in the first, from the ray tracer and from five
runs](docs/renders.png)

Scored on the 16 views kept out of training. PSNR and SSIM: higher is better. Distance error: the mean error of the
rendered distance to whatever each pixel shows.

| Run | PSNR | SSIM | Glossy ball | Striped ball | Distance error | Floor stops | Training | Rendering |
|---|---|---|---|---|---|---|---|---|
| NeRF | 29.9 dB | 0.972 | 25.5 dB | 24.8 dB | 5.5 cm | 98.4% | 14 min | 0.54 s |
| NeRF, raw coordinates | 19.0 dB | 0.807 | 23.7 dB | 17.0 dB | 14.5 cm | 97.0% | 13 min | 0.46 s |
| NeRF, no viewing direction | 29.6 dB | 0.970 | 25.1 dB | 24.5 dB | 5.3 cm | 98.4% | 14 min | 0.51 s |
| NeRF, one sampling pass | 29.4 dB | 0.967 | 25.8 dB | 24.2 dB | 4.9 cm | 98.9% | 10 min | 0.39 s |
| NeRF, white background only | 29.9 dB | 0.963 | 24.8 dB | 23.8 dB | 22.3 cm | 86.4% | 14 min | 0.54 s |
| Hash grid | 31.5 dB | 0.982 | 29.9 dB | 27.9 dB | 6.0 cm | 98.6% | 8 min | 0.92 s |
| Hash grid, white background only | 32.1 dB | 0.979 | 29.9 dB | 27.8 dB | 40.6 cm | 72.7% | 9 min | 0.93 s |
| Hash grid, 32 photographs | 27.2 dB | 0.961 | 29.5 dB | 25.9 dB | 5.8 cm | 98.8% | 9 min | 0.92 s |
| Hash grid, 16 photographs | 20.1 dB | 0.892 | 26.3 dB | 23.7 dB | 6.8 cm | 98.6% | 9 min | 0.93 s |
| Hash grid, 8 photographs | 16.7 dB | 0.740 | 19.7 dB | 16.6 dB | 10.4 cm | 98.1% | 8 min | 0.93 s |

Rendering is the time for one 100 x 100 picture on the laptop's GPU.

- **The hash grid is better and quicker to train**: 31.5 dB against 29.9 in 8 minutes against 14 (4,000 steps against
  6,000), with most of the gain on the two balls (29.9 against 25.5 dB on the glossy one, 27.9 against 24.8 on the
  striped one). It renders more slowly here, 0.92 s a picture against 0.54; in plain PyTorch, reading twelve tables at
  every sample probably costs more than the smaller network saves.
- **Without the sines and cosines NeRF fails.** Given raw coordinates it scores 19.0 dB, the striped ball becomes a
  blur (17.0 dB), and its distances are nearly three times as far off (14.5 cm against 5.5).
- **The viewing direction and the second pass matter little in this scene.** Without the direction NeRF loses 0.3 dB,
  and 0.4 dB on the glossy ball, whose highlight is the only thing in the scene that changes with the viewpoint. One
  pass of 144 evenly spread samples through one network loses 0.5 dB, with half the parameters and 27% less training
  time, and its distances are even a little better (4.9 cm against 5.5).
- **Good pictures can hide wrong geometry.** Trained in front of white only, both models render pictures as good as
  before (29.9 and 32.1 dB), yet their floor stops only 86% and 73% of the light, and their distance to it is off by
  31 and 61 cm instead of 4 to 5. With a new random background behind every ray, every model's floor stops 97% to
  99% of the light.
- **Fewer photographs hurt the pictures before the geometry.** Learning from 32 photographs instead of 64 costs the
  hash grid 4.3 dB, 16 cost 11.4 dB and 8 cost 14.8 dB, but the distances stay close to those with all 64 down to
  16 photographs (6.8 cm against 6.0) and are off by 10.4 cm only with 8.

Training all ten runs took 1.8 hours on the laptop's GPU, scoring them 2 minutes, and drawing the figures and the
turntable a little over a minute.

## How it works

1. **The scene** ([`nerf/scene.py`](nerf/scene.py)) is a ray tracer in numpy: a checkered floor tile, a glossy red
   ball, a striped ball, a blue box and two thin posts, with one light, hard shadows and a highlight that moves with
   the viewer. It renders 64 training photographs of 100 x 100 pixels from viewpoints spread over a dome around the
   scene, and 16 more that are only used for scoring. The floor tile is 2.6 units across; distances below call a unit
   a metre.
2. **A radiance field** ([`nerf/fields.py`](nerf/fields.py)) is a function from a point in space and a viewing
   direction to how solid that point is and what colour it shows.
   - *NeRF* (Mildenhall et al., 2020) writes the point as sines and cosines at ten doubling frequencies and gives
     them to a plain network of 0.13 million parameters. Without those frequencies a network of this kind can only
     draw smooth blurs. As in the original, there are two such networks, one for each of the two sampling passes
     described below: 0.25 million parameters in all.
   - *The hash grid* (Müller et al., 2022) keeps small learned vectors on the corners of twelve grids, from 16 to 512
     cells across. A point blends the eight corners around it in each grid, and a very small network turns the result
     into density and colour. The fine grids have more corners than the table has rows, so corners share rows
     through a hash. 1.58 million parameters, nearly all of them in the tables.
3. **Rendering** ([`nerf/render.py`](nerf/render.py)) walks along the ray of each pixel, asks the field at sample
   points, and adds up colour by how much light each stretch stops. A first pass of 48 evenly spread samples finds
   where the ray meets something; a second pass puts 96 more samples there.
4. **Training** ([`train.py`](train.py)) picks 1,024 random pixels from the photographs, renders them, and reduces
   the squared difference. Nothing but pictures and camera positions is given: the geometry has to be inferred.
   Every ray gets a new random background colour, in the photograph and in the rendering alike (see below).

Two things had to be fixed along the way:

- **The second pass missed hard surfaces.** A surface that falls between two first-pass samples puts all its weight
  on the far one, so the second pass sampled just behind the surface. Each weight is now spread onto its neighbours,
  as mip-NeRF does (Barron et al., 2021). With that, the two passes find the surface of a solid ball of known shape
  to 0.002 units, against 0.013 for the same 144 samples spread evenly; a test holds the gap.
- **The floor was see-through.** The first models rendered good pictures, yet their distance to the floor was far
  off. The surface was in the right place; it just did not stop all the light. In front of a white background, a
  pale floor and a darker floor that lets some white through make exactly the same photographs, so nothing in
  training chose between them. The ray tracer knows how much of each pixel the scene covers, so training now puts
  a different random colour behind every ray, and a see-through floor shows the wrong colour. The runs named
  `white-background` are trained the old way, to measure the difference.

## Limits

- **One synthetic scene** with exact camera positions. Real photographs need the cameras estimated first, and have
  lens distortion, exposure changes and unbounded backgrounds, none of which is handled here.
- **Small pictures**, 100 x 100 pixels, and a scene that fits in a box 4 units wide.
- **Each run was trained once**, with one seed.
- **Plain PyTorch on a laptop GPU.** The hash grid is the idea from Instant NGP, not its speed: the original gets its
  speed from hand-written GPU code and from skipping empty space, and this does neither.

## Run it

Python 3.9 or later. No data to download: the ray tracer makes the photographs.

```bash
pip install -r requirements.txt
python3 -m unittest discover -s tests -t .
python3 train.py --run hash                  # or nerf, nerf-no-encoding, nerf-no-direction, nerf-uniform, hash-32,
                                             # hash-16, hash-8, nerf-white-background, hash-white-background
python3 evaluate.py                          # scores every trained run on the 16 unseen views
python3 scripts/plot.py                      # the figures and the turntable
```

## Tests

26 tests. The ray tracer: what a ray hits on the floor, ball, box, post and background; shadows falling away from the
light; the highlight moving with the viewpoint; cameras looking at the scene; the photographs; and the cover map
giving the same picture in front of another colour as tracing it again would. Rendering: pixel rays agreeing with the
ray tracer's; evenly spread samples; compositing worked out by hand; a solid and a see-through surface that look
the same in front of white and different in front of black; the second pass sampling where the weight is, finding a
known surface, and beating the same number of even samples; how much light an even fog stops; the widening of
weights; PSNR and SSIM. Fields: the frequencies; output shapes and ranges; only colour depending on direction; the
hash grid reading exactly its eight corners, being continuous, and empty outside its box. Then saving, building every
run, training turning a see-through sheet solid, and a short fit improving views it was not trained on.

## Where the numbers come from

Every number in this README comes from running the code in this repository.

## License

MIT, see [LICENSE](LICENSE). The methods are from Mildenhall et al. (NeRF, 2020), Müller et al. (Instant NGP, 2022)
and Barron et al. (mip-NeRF, 2021).
