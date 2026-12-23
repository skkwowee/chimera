"""Forecast which directed pair will have an exposed angle at tick 32 given survival."""

import numpy as np
from crocoiteeuclaseyarrownet16 import fit, gpu
from crocoiteeuclasezenithnet16 import features, load, path, prior, store


def credit(d, tick, mode):
    k = str(tick) + "_"
    clear = d[k + "range"][:, :, 2]
    aim = d[k + "aim"][:, :, 0]
    trade = d[k + "cover"][:, :, 0].clip(0, 1)
    y = aim * clear * d["mask"]
    if mode == "free":
        y *= 1 - trade
    if mode == "reply":
        y *= trade
    return y / (0.25 + y.sum(1, keepdims=True))


def main():
    b, _, _, _ = load()
    with np.load(prior("data")) as f:
        d = dict(f)
    with np.load(path("data")) as f:
        keep = f["16_valid"] & f["32_valid"] & f["ok"]
    out = {}
    for mode in ("line", "free", "reply"):
        y = credit(d, 32, mode)
        out["observed_" + mode] = y
        out["carry_" + mode] = credit(d, 16, mode)
        for tag in ("cue", "shuffle", "help", "move") if mode == "line" else ("move",):
            raw = features(d, 16, "cue" if tag == "move" else tag)
            if tag == "move":
                raw = np.dstack([raw, d["16_motion"], d["16_cover"]])
            x = gpu(np.dstack([np.ones_like(raw[:, :, :1]), raw]))
            for split, p in fit(b, dict(mask=d["mask"], y=y), x, keep).items():
                out[f"{split}_{tag}_{mode}"] = p
            print(mode, tag)
    np.savez(store("contact"), **out)


if __name__ == "__main__":
    main()
