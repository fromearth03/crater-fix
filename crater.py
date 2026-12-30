"""Find craters in Moon height maps, then use them to work out where a spacecraft is.

Data: LRO LOLA height map, 64 pixels per degree (NASA PDS), and the Robbins (2018) crater catalogue (USGS).
The Moon is split by longitude, so the network is tested on ground it has never seen.
"""
import argparse
import concurrent.futures as cf
import io
import json
import pathlib
import urllib.request
import zipfile

import matplotlib
import numpy as np
import pandas as pd
import torch
from scipy.ndimage import gaussian_laplace, map_coordinates, maximum_filter
from torch import nn

matplotlib.use("Agg")
import matplotlib.pyplot as plt

DEM_URL = "https://pds-geosciences.wustl.edu/lro/lro-l-lola-3-rdr-v1/lrolol_1xxx/data/lola_gdr/cylindrical/img/ldem_64.img"
CRATER_URL = ("https://astrogeology.usgs.gov/ckan/dataset/f89f5478-b69a-486c-b9b5-30d7b0c5ad2b/resource/"
              "c4f25cc2-4f8a-4207-a845-5e176da3ac5a/download/lunar_crater_database_robbins_2018")
DATA, OUT = pathlib.Path("data"), pathlib.Path("results")
PPD, SIZE = 64, 256
KM_PER_DEG = 1737.4 * np.pi / 180
KM_PER_PX = KM_PER_DEG / PPD
D_MIN, D_MAX = 4.0, 50.0  # crater diameters in km, 8 to 105 pixels
LAT_MAX = 50
REGIONS = {"train": (3, 227), "val": (236, 262), "test": (271, 357)}  # degrees east
STRIDE = 2
START_KM = 15  # the lander starts with an error of up to this much in each direction
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load():
    DATA.mkdir(exist_ok=True)
    image, table = DATA / "ldem_64.img", DATA / "craters.csv"
    if not image.exists():
        urllib.request.urlretrieve(DEM_URL, image)
    if not table.exists():
        # The USGS server refuses Python's default client name.
        request = urllib.request.Request(CRATER_URL, headers={"User-Agent": "crater-fix/1.0 (research script)"})
        with urllib.request.urlopen(request, timeout=300) as reply:
            bundle = zipfile.ZipFile(io.BytesIO(reply.read()))
        table.write_bytes(bundle.read(max(bundle.infolist(), key=lambda f: f.file_size)))
    dem = np.fromfile(image, "<i2").reshape(180 * PPD, 360 * PPD)
    craters = pd.read_csv(table, usecols=["LAT_CIRC_IMG", "LON_CIRC_IMG", "DIAM_CIRC_IMG"])
    craters.columns = ["lat", "lon", "km"]
    craters["lon"] %= 360
    keep = craters.km.between(D_MIN, D_MAX) & (craters.lat.abs() < LAT_MAX + 5)
    return dem, craters[keep].reset_index(drop=True)


def cut(dem, lat, lon):
    """Height tile, 4 degrees tall. Longitude is stretched by cos(lat) so that craters stay round."""
    step = (np.arange(SIZE) - (SIZE - 1) / 2) / PPD
    rows = (90 - (lat - step)) * PPD - 0.5
    cols = (lon + step / np.cos(np.radians(lat))) * PPD - 0.5
    grid = np.meshgrid(rows, cols, indexing="ij")
    tile = map_coordinates(dem, grid, output=np.float32, order=1, mode="nearest") * 0.5
    tile -= np.median(tile)
    return tile / (tile.std() + 1e-3)


def project(craters, lat, lon):
    """Catalogue craters as x, y, radius in tile pixels."""
    near = craters[(craters.lat - lat).abs() < 2.4]
    x = (near.lon - lon) * np.cos(np.radians(lat)) * PPD + (SIZE - 1) / 2
    y = (lat - near.lat) * PPD + (SIZE - 1) / 2
    circles = np.stack([x, y, near.km / 2 / KM_PER_PX], 1).astype(np.float32)
    inside = (circles[:, :2] >= 0).all(1) & (circles[:, :2] < SIZE).all(1)
    return circles[inside]


def targets(circles):
    """Heat map with a peak at every crater centre, plus radius and sub-pixel position at the peaks."""
    n = SIZE // STRIDE
    heat, extra, mask = np.zeros((n, n), np.float32), np.zeros((3, n, n), np.float32), np.zeros((n, n), bool)
    ys, xs = np.mgrid[:n, :n]
    for x, y, r in circles[np.argsort(-circles[:, 2])]:
        cx, cy = x / STRIDE, y / STRIDE
        ix, iy = min(int(cx), n - 1), min(int(cy), n - 1)
        sigma = max(1.0, r / STRIDE / 4)
        heat = np.maximum(heat, np.exp(-((xs - ix) ** 2 + (ys - iy) ** 2) / (2 * sigma ** 2)))
        extra[:, iy, ix], mask[iy, ix] = (np.log(r), cx - ix, cy - iy), True
    return heat, extra, mask


def turn(x, heat, wanted, mask, rng):
    """Mirror or turn a batch at random. The Moon has no up or down, so all 8 versions of a tile are valid."""
    if rng.random() < 0.5:
        x, heat, wanted, mask = (v.flip(-1) for v in (x, heat, wanted, mask))
        wanted = torch.stack([wanted[:, 0], 1 - 1 / STRIDE - wanted[:, 1], wanted[:, 2]], 1)
    if rng.random() < 0.5:
        x, heat, wanted, mask = (v.flip(-2) for v in (x, heat, wanted, mask))
        wanted = torch.stack([wanted[:, 0], wanted[:, 1], 1 - 1 / STRIDE - wanted[:, 2]], 1)
    if rng.random() < 0.5:
        x, heat, wanted, mask = (v.transpose(-1, -2) for v in (x, heat, wanted, mask))
        wanted = wanted[:, [0, 2, 1]]
    return x, heat, wanted, mask


def block(a, b):
    return nn.Sequential(nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(True),
                         nn.Conv2d(b, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(True))


class CraterNet(nn.Module):
    def __init__(self, width=32, depth=5):
        super().__init__()
        sizes = [min(width * 2 ** i, 384) for i in range(depth + 1)]
        self.down = nn.ModuleList([block(1 if i == 0 else sizes[i - 1], sizes[i]) for i in range(depth + 1)])
        self.up = nn.ModuleList([nn.ConvTranspose2d(sizes[i + 1], sizes[i], 2, 2) for i in reversed(range(1, depth))])
        self.join = nn.ModuleList([block(sizes[i] * 2, sizes[i]) for i in reversed(range(1, depth))])
        self.pool = nn.MaxPool2d(2)
        self.heat, self.extra = nn.Conv2d(sizes[1], 1, 1), nn.Conv2d(sizes[1], 3, 1)
        nn.init.constant_(self.heat.bias, -4.0)

    def forward(self, x):
        kept = []
        for i, layer in enumerate(self.down):
            x = layer(x if i == 0 else self.pool(x))
            kept.append(x)
        for up, join, skip in zip(self.up, self.join, reversed(kept[1:-1])):
            x = join(torch.cat([up(x), skip], 1))
        return self.heat(x)[:, 0], self.extra(x)


def loss_fn(logit, extra, heat, wanted, mask):
    """Focal loss for the centres (as in CenterNet) and L1 for radius and position."""
    chance = torch.sigmoid(logit).clamp(1e-5, 1 - 1e-5)
    peak = mask.float()
    focal = -(peak * (1 - chance) ** 2 * chance.log() + (1 - peak) * (1 - heat) ** 4 * chance ** 2 * (1 - chance).log())
    count = peak.sum().clamp(min=1)
    return focal.sum() / count + ((extra - wanted).abs() * peak[:, None]).sum() / count


def overlap(a, b):
    """Shared area divided by joint area for two sets of circles, every pair."""
    d = np.hypot(a[:, None, 0] - b[None, :, 0], a[:, None, 1] - b[None, :, 1])
    r, s = np.broadcast_to(a[:, None, 2], d.shape), np.broadcast_to(b[None, :, 2], d.shape)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.arccos(np.clip((d ** 2 + r ** 2 - s ** 2) / (2 * d * r), -1, 1))
        q = np.arccos(np.clip((d ** 2 + s ** 2 - r ** 2) / (2 * d * s), -1, 1))
    lens = r ** 2 * (p - np.sin(2 * p) / 2) + s ** 2 * (q - np.sin(2 * q) / 2)
    shared = np.where(d >= r + s, 0, np.where(d <= abs(r - s), np.pi * np.minimum(r, s) ** 2, lens))
    return shared / (np.pi * (r ** 2 + s ** 2) - shared)


def thin(found):
    """Keep the strongest of any circles that cover nearly the same ground. found = x, y, r, score."""
    found = found[np.argsort(-found[:, 3])]
    if len(found) < 2:
        return found
    same, keep = overlap(found, found) > 0.4, []
    for i in range(len(found)):
        if not same[i, keep].any():
            keep.append(i)
    return found[keep]


@torch.no_grad()
def detect(net, tiles, floor=0.1):
    out = []
    for start in range(0, len(tiles), 32):
        x = torch.from_numpy(np.stack(tiles[start:start + 32]))[:, None].to(DEVICE)
        logit, extra = net(x)
        chance = torch.sigmoid(logit)
        peak = (chance == nn.functional.max_pool2d(chance[:, None], 3, 1, 1)[:, 0]) & (chance > floor)
        for i in range(len(x)):
            order = chance[i][peak[i]].argsort(descending=True)[:300]
            iy, ix = (v[order] for v in torch.where(peak[i]))
            log_r, dx, dy = extra[i][:, iy, ix].cpu().numpy()
            score = chance[i][iy, ix].cpu().numpy()
            iy, ix = iy.cpu().numpy(), ix.cpu().numpy()
            out.append(thin(np.stack([(ix + dx) * STRIDE, (iy + dy) * STRIDE, np.exp(log_r), score], 1)))
    return out


def blobs(tile):
    """Baseline without learning: round hollows found with a Laplacian of Gaussian at many sizes."""
    sigmas = np.geomspace(2.8, 37, 16)
    stack = np.stack([gaussian_laplace(tile, s) * s ** 2 for s in sigmas])
    level, y, x = np.where((stack == maximum_filter(stack, (3, 7, 7))) & (stack > 0.05))
    return thin(np.stack([x, y, sigmas[level] * np.sqrt(2), stack[level, y, x]], 1).astype(float))


def match(found, truth):
    """Pair detections with catalogue craters, strongest first. A pair needs at least half its area in common."""
    pairs = np.full(len(found), -1)
    if len(found) and len(truth):
        table = overlap(found, truth)
        for i in np.argsort(-found[:, 3]):
            j = table[i].argmax()
            if table[i, j] >= 0.5:
                pairs[i], table[:, j] = j, 0
    return pairs


def score(found, truth, floor):
    """Craters whose centre is in the outer 5 percent of a tile are left out, because they are cut off."""
    edge, right, false, missed, sizes = SIZE * 0.05, 0, 0, 0, []
    inner = lambda c: ((c[:, :2] > edge) & (c[:, :2] < SIZE - edge)).all(1)
    for f, t in zip(found, truth):
        f = f[f[:, 3] >= floor]
        pairs = match(f, t)
        right += int((pairs[inner(f)] >= 0).sum())
        false += int((pairs[inner(f)] < 0).sum())
        hit = np.isin(np.arange(len(t)), pairs) & inner(t)
        missed += int((inner(t) & ~hit).sum())
        sizes += list(zip(t[inner(t), 2] * 2 * KM_PER_PX, hit[inner(t)]))
    precision, recall = right / max(right + false, 1), right / max(right + missed, 1)
    return {"precision": round(precision, 3), "recall": round(recall, 3), "f1": round(2 * precision * recall / max(precision + recall, 1e-9), 3)}, np.array(sizes)


def locate(found, catalogue, reach=1.1 * START_KM / KM_PER_PX):
    """Shift between detected craters and the catalogue map: every pair of similar size votes, the largest cluster wins."""
    if len(found) < 3 or len(catalogue) < 3:
        return None
    shift = catalogue[None, :, :2] - found[:, None, :2]
    ratio = np.abs(np.log(found[:, None, 2] / catalogue[None, :, 2]))
    votes = shift[(ratio < 0.2) & (np.abs(shift) <= reach).all(2)]
    if len(votes) < 3:
        return None
    near = np.hypot(*(votes[:, None] - votes[None]).transpose(2, 0, 1)) < 3
    winner = near.sum(1).argmax()
    return np.median(votes[near[winner]], 0) if near[winner].sum() >= 4 else None


def grid(region):
    west, east = REGIONS[region]
    for lat in np.arange(-LAT_MAX + 2, LAT_MAX - 1, 3.6):
        for lon in np.arange(west, east, 3.6 / np.cos(np.radians(lat))):
            yield lat, lon


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tiles", type=int, default=8000)
    parser.add_argument("--epochs", type=int, default=40)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    dem, craters = load()
    print("height map", dem.shape, "craters", len(craters), DEVICE, flush=True)
    rng = np.random.default_rng(0)
    west, east = REGIONS["train"]
    limit = np.sin(np.radians(LAT_MAX - 2))
    spots = [(np.degrees(np.arcsin(rng.uniform(-limit, limit))), rng.uniform(west, east)) for _ in range(args.tiles)]

    def prepare(spot):
        return cut(dem, *spot), *targets(project(craters, *spot))

    with cf.ThreadPoolExecutor(4) as pool:
        ready = list(pool.map(prepare, spots))
        areas = {r: list(grid(r)) for r in ("val", "test")}
        tiles = {r: list(pool.map(lambda s: cut(dem, *s), a)) for r, a in areas.items()}
    truth = {r: [project(craters, *s) for s in a] for r, a in areas.items()}
    print({r: len(a) for r, a in areas.items()}, flush=True)
    with cf.ProcessPoolExecutor(4) as pool:
        simple = {r: list(pool.map(blobs, tiles[r], chunksize=8)) for r in ("val", "test")}
    print("baseline done", flush=True)

    torch.manual_seed(0)
    net = CraterNet().to(DEVICE)
    optim = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-2)
    steps = len(ready) // 32
    plan = torch.optim.lr_scheduler.OneCycleLR(optim, 2e-3, total_steps=args.epochs * steps)
    scaler = torch.amp.GradScaler(DEVICE, enabled=DEVICE == "cuda")
    data = [torch.from_numpy(np.stack([r[i] for r in ready])) for i in range(4)]
    del ready
    floors = np.arange(0.15, 0.6, 0.05)
    best, best_state = -1, None
    for epoch in range(args.epochs):
        net.train()
        for pick in torch.randperm(len(data[0]))[:steps * 32].view(steps, 32):
            x, heat, wanted, mask = turn(*(d[pick].to(DEVICE) for d in data), rng)
            with torch.autocast(DEVICE, enabled=DEVICE == "cuda"):
                logit, extra = net(x[:, None])
            loss = loss_fn(logit.float(), extra.float(), heat, wanted, mask)
            optim.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optim)
            scaler.update()
            plan.step()
        if epoch % 4 == 3 or epoch == args.epochs - 1:
            found = detect(net.eval(), tiles["val"])
            results = [(score(found, truth["val"], f)[0], f) for f in floors]
            top, floor = max(results, key=lambda r: r[0]["f1"])
            print(epoch, round(loss.item(), 3), top, round(float(floor), 2), flush=True)
            if top["f1"] > best:
                best, best_floor = top["f1"], floor
                best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    torch.save(net.state_dict(), OUT / "craternet.pt")

    found = detect(net.eval(), tiles["test"])
    ours, sizes = score(found, truth["test"], best_floor)
    choices = np.quantile(np.concatenate([b[:, 3] for b in simple["val"]]), np.linspace(0, 0.99, 50))
    blob_floor = max(choices, key=lambda f: score(simple["val"], truth["val"], f)[0]["f1"])
    theirs, blob_sizes = score(simple["test"], truth["test"], blob_floor)

    # Navigation test: the lander believes it is up to START_KM away from its true position in each direction.
    fixes = {}
    for name, circles, floor in (("network", found, best_floor), ("baseline", simple["test"], blob_floor)):
        errors, rng = [], np.random.default_rng(1)  # both methods start from the same wrong positions
        for (lat, lon), f in zip(areas["test"], circles):
            wrong = rng.uniform(-START_KM, START_KM, 2) / KM_PER_PX
            believed = lat - wrong[1] / PPD, lon + wrong[0] / PPD / np.cos(np.radians(lat))
            answer = locate(f[f[:, 3] >= floor], project(craters, *believed))
            errors.append(np.hypot(*(answer + wrong)) * KM_PER_PX if answer is not None else np.inf)
        errors = np.array(errors)
        good = errors < 2
        fixes[name] = {"tiles": len(errors), "position_found_within_2km": round(float(good.mean()), 3),
                       "no_answer": round(float(np.isinf(errors).mean()), 3), "wrong_answer": round(float((np.isfinite(errors) & ~good).mean()), 3),
                       "median_error_m_when_found": round(float(np.median(errors[good]) * 1000)) if good.any() else None}
    bands = [(4, 8), (8, 16), (16, 50)]
    result = {"training_tiles": args.tiles, "test_tiles": len(areas["test"]), "test_craters": len(sizes), "network": ours, "baseline": theirs,
              "recall_by_diameter_km": {f"{a}-{b}": {n: round(float(s[(s[:, 0] >= a) & (s[:, 0] < b), 1].mean()), 3) for n, s in (("network", sizes), ("baseline", blob_sizes))} for a, b in bands},
              "navigation": fixes}
    (OUT / "results.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))

    figure, axes = plt.subplots(1, 3, figsize=(15, 5.3))
    for axis, i in zip(axes, rng.choice(len(found), 3, replace=False)):
        axis.imshow(tiles["test"][i], cmap="gray", vmin=-2.5, vmax=2.5)
        for circles, colour in ((truth["test"][i], "#2ca25f"), (found[i][found[i][:, 3] >= best_floor], "#d94801")):
            for x, y, r in circles[:, :3]:
                axis.add_patch(plt.Circle((x, y), r, fill=False, color=colour, lw=1.2))
        axis.set_title(f"{areas['test'][i][0]:.1f} N, {areas['test'][i][1]:.1f} E", fontsize=10)
        axis.axis("off")
    figure.suptitle("Unseen ground. Green: catalogue. Orange: network. Each tile is 121 km wide.")
    figure.tight_layout()
    figure.savefig(OUT / "craters.png", dpi=130)


if __name__ == "__main__":
    main()
