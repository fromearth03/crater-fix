import numpy as np
import pandas as pd
import torch

import crater


def test_crater_lands_where_the_height_map_has_it():
    dem = np.zeros((180 * 64, 360 * 64), np.int16)
    lat, lon = 30.5, 100.7
    dem[int((90 - lat) * 64), int(lon * 64)] = -8000
    tile = crater.cut(dem, 30.0, 100.0)
    y, x = np.unravel_index(tile.argmin(), tile.shape)
    circle = crater.project(pd.DataFrame({"lat": [lat], "lon": [lon], "km": [10.0]}), 30.0, 100.0)[0]
    assert abs(circle[0] - x) <= 1 and abs(circle[1] - y) <= 1


def test_overlap_of_circles():
    a = np.array([[0, 0, 2.0]])
    b = np.array([[0, 0, 2.0], [0, 0, 1.0], [9, 0, 2.0]])
    assert np.allclose(crater.overlap(a, b), [[1, 0.25, 0]])


def test_match_uses_each_crater_once():
    found = np.array([[10, 10, 5, 0.9], [10.5, 10, 5, 0.8]])
    assert crater.match(found, np.array([[10, 10, 5.0]])).tolist() == [0, -1]


def test_locate_recovers_a_known_shift():
    rng = np.random.default_rng(0)
    world = np.column_stack([rng.uniform(0, 256, (30, 2)), rng.uniform(4, 20, 30)])
    seen = world - [12, -7, 0]
    assert np.allclose(crater.locate(seen, world), [12, -7], atol=0.5)


def test_targets_and_network_shapes_agree():
    heat, extra, mask = crater.targets(np.array([[100.0, 60.0, 9.0]], np.float32))
    assert heat[30, 50] == 1 and mask.sum() == 1
    logit, out = crater.CraterNet(width=4)(torch.zeros(1, 1, 256, 256))
    assert logit.shape[1:] == heat.shape and out.shape[1:] == extra.shape


def test_turned_targets_still_point_at_the_crater():
    dem = np.zeros((1, 256, 256), np.float32)
    dem[0, 61, 101] = 1  # row, column
    heat, extra, mask = crater.targets(np.array([[101.0, 61.0, 9.0]], np.float32))
    batch = [torch.from_numpy(dem)] + [torch.from_numpy(v)[None] for v in (heat, extra, mask)]
    for seed in range(20):
        x, h, w, m = crater.turn(*batch, np.random.default_rng(seed))
        row, column = divmod(int(x[0].argmax()), 256)
        iy, ix = divmod(int(m[0].float().argmax()), 128)
        assert (ix + float(w[0, 1, iy, ix])) * 2 == column and (iy + float(w[0, 2, iy, ix])) * 2 == row
        assert h[0, iy, ix] == 1
