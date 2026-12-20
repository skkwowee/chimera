"""Add 48 training-only development demos without changing scored events."""

import numpy as np
from allhit16 import extract, sources
from history16 import OUT, development, load_forecasts


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    extra = d.iloc[n:]
    assert (extra.fold == -1).all()
    names = extra.series.astype(str) + "/" + extra.demo
    paths = {name: path for path, name in sources() if name in set(names)}
    assert len(paths) == names.nunique() == 48
    root = OUT / "alltrain_local"
    root.mkdir(exist_ok=True)
    items = [dict(np.load(OUT / "allhit-local.npz"))]
    assert items[0]["r"].max() < n
    for name, rows in extra.groupby(names, sort=False):
        dest = root / (name.replace("/", "_") + ".npz")
        if not dest.exists():
            np.savez(dest, **extract(paths[name], rows, name, set()))
        item = dict(np.load(dest))
        assert np.isin(item["r"], rows.index).all()
        items.append(item)
        if len(items) % 5 == 0:
            print(len(items) - 1, flush=True)
    data = {key: np.concatenate([z[key] for z in items]) for key in items[0]}
    assert (data["r"] >= n).sum() == len(data["r"]) - len(items[0]["r"])
    np.savez(OUT / "alltrain-local.npz", **data)
    print("additional training injuries", (data["r"] >= n).sum())


if __name__ == "__main__":
    main()
