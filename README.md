# crater-fix

![Craters found by the network on three unseen areas of the Moon](pictures/cover.webp)

Can a spacecraft tell where it is over the Moon by looking at craters?

There is no GPS at the Moon. A lander can compare the craters below it with a crater map, the way a sailor compares a coastline with a chart. This project trains a network to find craters in NASA height data, then uses them to correct a position that is wrong by up to 15 km in each direction. All tests are on ground the network has never seen.

![Three test tiles with catalogue craters in green and detected craters in orange](results/craters.png)

## Result

Finding craters, on 583 unseen tiles with 8,471 catalogue craters:

| | Precision | Recall | F1 |
|---|---|---|---|
| Network | **0.711** | **0.647** | **0.678** |
| Baseline without learning | 0.074 | 0.314 | 0.120 |

Finding the position from those craters, on the same 583 tiles:

| | Position found (within 2 km) | No answer | Wrong answer | Typical error when found |
|---|---|---|---|---|
| Network | **56.1%** | 43.9% | **0.0%** | **172 m** |
| Baseline without learning | 25.0% | 73.1% | 1.9% | 280 m |

What this shows:

- When the network gives a position, it was right in every test tile. When there are too few matching craters it gives no answer, which is the safe way to fail.
- The typical error of 172 m is less than half a pixel of the height map (474 m), because many craters are averaged.
- It still gives no answer in 44% of single tiles. A real lander would combine many pictures along its path, which this project does not do.
- The network misses about one crater in three. It is weakest on the smallest ones (61% found at 4 to 8 km, 74% at 8 to 16 km).
- Training on mirrored and turned tiles mattered. Without it, the network began to memorise its training ground after a few rounds and reached a test F1 of 0.636.

## How it works

- A height map tile of 256 by 256 pixels (121 km wide) goes into a small U-Net. It marks crater centres with a heat map and gives the radius at each centre, as in CenterNet.
- The Moon is split by longitude: 3 to 227 degrees east for training, 236 to 262 for choosing settings, 271 to 357 for the test. No test ground is ever seen in training.
- The baseline has no learning. It looks for round hollows of many sizes with a Laplacian of Gaussian filter.
- A crater counts as found when at least half of the joint area of the two circles is shared.
- Position test: the lander believes it is somewhere up to 15 km off in each direction. Each pair of a detected crater and a catalogue crater of similar size votes for a shift, and the largest group of votes gives the position.

## Data

- [LOLA](https://pds-geosciences.wustl.edu/missions/lro/lola.htm) height map from NASA's Lunar Reconnaissance Orbiter, 64 pixels per degree (474 m per pixel)
- [Robbins (2018)](https://doi.org/10.1029/2018JE005592) crater catalogue, published by USGS. This project uses craters from 4 to 50 km in diameter.

## Run it

```
pip install -r requirements.txt
pytest
python crater.py
```

It downloads the height map and the catalogue, then trains one network. Use a GPU.

The full run took 49 minutes on a Tesla T4.

## Limits

- The input is a height map, not a camera picture. A camera would have to deal with shadows and changing light, which is a harder problem.
- The position test only has an error sideways. Height, tilt and rotation of the spacecraft are taken as known.
- The baseline is simple. It marks every round hollow, so most of its detections are not in the catalogue. Better methods without learning exist.
- Some detections that count as wrong may be real craters that the catalogue lists with another size or not at all. This was not checked by hand.
- Only ground between 50 degrees south and 50 degrees north was used. The south pole, where many landings are planned, is not covered.
- The network was trained once per setting, so small differences may be chance.
