"""Paired scores inside the projected-opening subset, before applying any thresholds."""

import pandas as pd
from crocoiteeuclasesateenjudge16 import OUT, compare, data, folds, pairs, read, store, weave


def main():
    b, d, src, n, f = data()
    a = read("data", weave)
    z = read("open", store)
    e, rev, *_ = pairs(a)
    ix = z["ix"]
    e, rev = e[ix], rev[ix]
    i = a["i"][e]
    r = a["r"][i]
    y = z["y"]
    core = i < len(src)
    multiple = f["live"].reshape(-1, 2, 5).sum(2).min(1) > 1
    multi = core & multiple[i.clip(max=len(src) - 1)]
    rows = []
    for k, _, _ in folds(b, src):
        p = {name[len(k) :]: q for name, q in z.items() if name.startswith(k)}
        for tag in ["focus", "cue"]:
            q = read(tag, store)[k + tag + "late"]
            p["race" + tag] = q[e] + q[rev]
        p["blend"] = (p["racefocus"] + p["prior"]) / 2
        p["coverblend"] = (p["racefocus"] + p["cover"]) / 2
        vals = {name: ((q - y) ** 2)[:, None] for name, q in p.items()}
        tests = [
            ("path", "base"),
            ("lag", "path"),
            ("lag", "wrong"),
            ("lag", "back"),
            ("prior", "path"),
            ("cue", "prior"),
            ("cue", "swap"),
            ("cover", "prior"),
            ("prior", "racefocus"),
            ("racecue", "racefocus"),
            ("blend", "racefocus"),
            ("blend", "prior"),
            ("cover", "rotated"),
            ("cover", "team"),
            ("cover", "enemy"),
            ("coverblend", "blend"),
            ("coverblend", "racefocus"),
        ]
        for name, mask in [("all", core), ("multi", multi)]:
            compare(rows, d, r, mask, 0, name, k[:-1], vals, tests, ["pair"])
    print(core.sum(), sum(y[core]), multi.sum(), sum(y[multi]))
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasesateenrank.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
