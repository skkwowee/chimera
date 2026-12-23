"""Direct development baselines for any opening by the next kill."""

import numpy as np
import pandas as pd
from crocoiteeuclaseazuriteproject16 import FILE, RAY
from crocoiteeuclaseazuritescore16 import COVER, DATA, OUT, SPLITS, components, labels, load, score, units
from crocoiteeuclaselapisisolate16 import m
from crocoiteeuclasespheneangle16 import links
from crocoitefeednet16 import degrees


def main():
    b, z, d0, _ = load()
    _, _, t, _, _ = labels(b, z)
    s = b["s"]
    ids, r = np.unique(z["r"][s], return_inverse=True)
    with np.load(DATA) as obj:
        d = dict(obj)
    a = d["a"]
    known = d["ok"] | (t[:, 0] > 128)
    new = (d["future"] & ~d["before"][d["obs"]]).any(1) & d["ok"]
    plan = units(dict(r=ids), r, dict(all=known))
    print(known.sum(), new.sum())
    i, j, h, rr, ss = links()
    n = np.arange(len(r))[:, None]
    x = z["x"][s, 4]
    aim = np.exp(-degrees(x)[n, i, j] / 30)
    view = z["view"][s, 3][n, i, j]
    alive = b["mask"].reshape(len(r), 50)
    clear = x[n, i, 14] <= 0
    open_now = (degrees(x)[n, i, j] <= 55) & view & clear
    terms = []
    with np.load(RAY) as f:
        for key in ("forward", "observer", "target", "reverse"):
            ray = f[key].reshape(len(r), 50, 3).any(2)
            possible = alive & ~open_now & ray
            terms.extend([possible.sum(1), (possible * aim).sum(1), (possible * aim).max(1)])
    terms.extend([(alive * view).sum(1), (alive * view * aim).max(1), (open_now & alive).sum(1)])
    raw = np.c_[b["state"], np.stack(terms, 1)]
    rows = []
    with np.load(FILE) as ray, np.load(COVER) as c:
        for split in SPLITS:
            _, mass, _ = components(b, d, c, split)
            forecasts = {k: np.zeros(len(r)) for k in ("constant", "state", "direct", "zero")}
            for train, test in zip(b[split + "_tr"], b[split + "_te"], strict=True):
                use = train & known
                forecasts["constant"][test] = new[use].mean()
                for name, features in [("state", b["state"]), ("direct", raw)]:
                    xx, st = m.transform(features, use)
                    w = m.logistic(xx, new[use].astype(float), penalty=120)
                    forecasts[name][test] = m.expit(st(features[test]) @ w)
            for mode in ("forward", "joint", "react", "target"):
                p = ray[split + "_" + mode][:, :, 0] * (~d["before"])
                forecasts[mode] = np.bincount(a, weights=mass * (1 - (1 - p).prod(1)), minlength=len(r))
            forecasts["mix"] = (forecasts["direct"] + forecasts["forward"]) * 0.5
            vals = {name: np.c_[(p - new) ** 2, p - new] for name, p in forecasts.items()}
            for ref in ("direct", "forward"):
                score(rows, d0, plan, split, "opening", vals, ["brier", "bias"], ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseazuritedirect.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
