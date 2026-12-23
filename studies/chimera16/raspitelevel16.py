"""Raspite. Transfer vertical separation and exposed lines to all
living attackers with the same compact casualty forecast. The
screen proxy combines sampled body rays and a flash flag.
"""

import numpy as np
import pandas as pd
from adamitenet16 import RAYS, align
from mimetitebridge16 import development, forms, g, law, load, m, masks, read, roster
from mimetitefinal16 import estimate
from raspiteroster16 import FILE


def main():
    z, _, bank = read(FILE)
    d = development()[0]
    meta = d.iloc[z["r"]].reset_index(drop=True)
    w = load(z)
    core, us, them, a, b = roster(z)
    arms = forms(z, w, core)
    compact = np.c_[core, arms["only"][0]]
    with np.load(RAYS) as f:
        idx = align(f, z)
        pose = f["pose"][idx]
        pos = pose[:, :, :3]
        ray = f["rays"][idx, 5:, :5, 0, 1].transpose(0, 2, 1)
    screen = ray * (pose[:, None, 5:, 14] <= 0)
    gap = np.linalg.norm(pos[:, :5, None] - pos[:, None, 5:], axis=3)
    near = np.exp(-gap / 500) * z["live"][:, :5, None] * z["live"][:, None, 5:]
    space = (
        np.c_[near.max(2).sum(1), near.sum((1, 2))]
        * (np.where(z["u"] < 5, 1.0, -1.0) / z["live"][:, :5].sum(1).clip(min=1))[:, None]
    )
    level = np.exp(-np.abs(pos[:, :5, None, 2] - pos[:, None, 5:, 2]) / 100)

    def group(weight):
        return (
            np.c_[weight.max(2).sum(1), weight.sum((1, 2))]
            * (np.where(z["u"] < 5, 1.0, -1.0) / z["live"][:, :5].sum(1).clip(min=1))[:, None]
        )

    height = group(near * level)
    opened = group(near * screen)
    plain = np.c_[compact, space]
    variants = dict(
        base=plain, level=np.c_[plain, height], open=np.c_[plain, opened], full=np.c_[plain, height, opened]
    )
    rows = []
    i, j = np.indices((6, 6)).reshape(2, -1)
    code = np.eye(11)[j - i + 5]
    for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        mass = law(bank[split + "_stride"][:, :36], z) @ code
        pred = {k: (estimate(z, cv, v, b - a) * mass).sum(1) for k, v in variants.items()}
        loss = {k: ((p - z["win"]) ** 2)[:, None] for k, p in pred.items()}
        print(split, {k: round(float(v.mean()), 7) for k, v in loss.items()}, flush=True)
        for scope, ix in masks(z, w, us, them).items():
            for k, c in [("base", "level"), ("base", "open"), ("base", "full"), ("level", "full"), ("open", "full")]:
                if k in loss:
                    g.summarize(
                        rows, meta.iloc[ix], "brier", split, scope, k + "_vs_" + c, ["win"], loss[k][ix], loss[c][ix]
                    )
    pd.DataFrame(rows).to_csv(m.OUT / "raspitelevel.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
