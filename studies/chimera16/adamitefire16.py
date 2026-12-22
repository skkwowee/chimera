"""Adamite. Can the shooter fire again, and when might the nearest rival fire?
Development only. After each missed report select the living rival
closest to the shooter's crosshair at the last pose. Labels are next
firearm reports by either player, not necessarily directed at each other.
Round end stops observation. Apply empirical Bayes
smoothing using training counts. Fit each player separately within
shooter and rival roles. Series uncertainty fixes predictions.
"""

import numpy as np
import pandas as pd
from adamitenet16 import RAYS, align, k
from adamitenow16 import current, proxy, rotate
from johannsenitenet16 import forward
from scoroditevalue16 import eye
from seranditescore16 import FILE, development, g, m, read, scopes


def rival(z):
    with np.load(RAYS) as f:
        x = f["pose"][align(f, z)]
    p = eye(x)
    headings = k.position(x[:, None], 0)[1]
    u = z["u"]
    r = np.arange(len(u))
    dist = p - p[r, u, None]
    dist[:, :, 2] -= 12
    angle = (dist * headings[r, u, None]).sum(2) / np.linalg.norm(dist, axis=2).clip(1)
    valid = z["live"] & (np.arange(10) // 5 != u[:, None] // 5)
    assert valid.any(1).all()
    return np.where(valid, angle, -2).argmax(1)


def features(z, players):
    row = np.arange(len(players))[:, None]
    clock = (100 * z["r"][:, None] + players) * 10**7 + z["t"][:, None]
    events = k.events()
    shot = forward(events, clock, "shot")
    reports = events["shot"]
    last = np.searchsorted(reports, clock, side="right") - 1
    age = np.where(last >= 0, clock - reports[last.clip(min=0)], 999)
    activity = np.searchsorted([0, 5, 12, 32], age)
    exact, ammo, wait, stats = current(z)
    alternate = rotate(z["live"])[row, players]
    grid = proxy(z)
    designs = {}
    for name in ("old", "age", "family", "cadence", "now", "wrong", "burst"):
        if name in ("now", "wrong", "burst"):
            item, stock = exact, ammo
        else:
            item, stock = grid(name)
        load = item[row, players]
        family = (load[:, :, :4] @ np.arange(1, 5)).astype(int)
        rounds = stock[row, players]
        coarse = activity * 10 + family * 2 + (rounds <= 2)
        ready = load[:, :, 5]
        if name == "wrong":
            ready = exact[row, alternate, 5]
        delay = -10 * np.log(ready.clip(min=1e-9))
        delay = np.where(load[:, :, 4] > 0, delay, 999)
        fine = coarse * 10 + np.searchsorted([0.5, 3.5, 5.5, 7.5, 9.5, 15.5, 31.5, 128], delay)
        if name == "burst":
            fine = fine * 3 + np.searchsorted([0.5, 3.5], np.nan_to_num(stats[row, players, 1]))
        designs[name] = (coarse, fine)
    return shot, designs


def fit(y, cv, coarse, fine):
    p = np.empty_like(y, dtype=float)
    for tr, te in zip(*cv, strict=True):
        n = np.bincount(coarse[tr], minlength=50)
        hits = np.bincount(coarse[tr], weights=y[tr], minlength=50)
        prior = (hits + 10 * y[tr].mean()) / (n + 10)
        count = np.bincount(fine[tr], minlength=1500)
        obs = np.bincount(fine[tr], weights=y[tr], minlength=1500)
        p[te] = (obs[fine[te]] + 25 * prior[coarse[te]]) / (count[fine[te]] + 25)
    return p


def main():
    z, _, _ = read(FILE)
    d = development()[0]
    meta = d.iloc[z["r"]].reset_index(drop=True)
    players = np.c_[z["u"], rival(z)]
    shot, designs = features(z, players)
    rows = []
    for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        scores = {}
        for name, (coarse, fine) in designs.items():
            losses = []
            labels = []
            for j, role in enumerate(("shooter", "rival")):
                for tick in (4, 8, 16, 32):
                    y = shot[:, j] <= tick
                    p = fit(y, cv, coarse[:, j], fine[:, j])
                    labels.append(role + str(tick))
                    losses.append((p - y) ** 2)
            scores[name] = np.stack(losses, 1)
        for scope, i in scopes(z).items():
            for a, b in [
                ("old", "age"),
                ("old", "family"),
                ("family", "cadence"),
                ("old", "now"),
                ("cadence", "now"),
                ("wrong", "now"),
                ("now", "burst"),
            ]:
                g.summarize(
                    rows, meta.iloc[i], "brier", split, scope, a + "_vs_" + b, labels, scores[a][i], scores[b][i]
                )
        print(split, {k: v.mean(0).round(5).tolist() for k, v in scores.items()}, flush=True)
    pd.DataFrame(rows).to_csv(m.OUT / "adamitefire.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
