"""Factor CT victory into initiation and conversion, or predict victory directly."""

import numpy as np
from crocoiteeuclaseshuttlelaw16 import data, folds, heddle, read, store, weave
from crocoiteeuclaseweaverace16 import predict


def options(h, g, s):
    rich = h["rich"]
    live = s["live"]
    reach = s["reach"] * g["live"]

    def peak(z):
        return np.where(live, z, -10).max(1)

    def top(z):
        return np.where(live[:, :, None], z, -10).max(1)

    def team(v):
        return (v * reach).reshape(-1, 2, 5).sum(2)

    close = s["stat"][:, :, 2]
    stat = np.c_[rich, peak(close), peak(close * s["stat"][:, :, 0]), peak(s["stat"][:, :, 1] * s["stat"][:, :, 3])]
    yield "route", rich
    yield "space", stat
    for tag, key in [("move", "rates"), ("wrong", "wrong")]:
        x = s[key]
        motion = np.c_[stat, top(x), peak(s["stat"][:, :, 1] * x[:, :, 1])]
        yield tag, motion
        if key == "rates":
            yield "gaze", np.c_[motion, top(s["gaze"]), peak(close * s["gaze"][:, :, 2])]
            yield "team", np.c_[motion, team(s["toward"]), team(s["move"]), team(s["closing"])]
    yield "pressure", np.c_[rich, top(s["gaze"])]


def main():
    b, *_ = data()
    h = read("data", weave)
    g = read("grid", heddle)
    s = read("access", store)
    hit = s["who"] >= 0
    won = h["win"] == 0
    assert not (won & ~hit).any()
    print(
        "contact/no contact CT conversion",
        [(int(mask.sum()), int(won[mask].sum())) for mask in [hit & s["contact"], hit & ~s["contact"]]],
    )
    out = {}
    r = h["r"]
    for tag, x in options(h, g, s):
        for k, tr, te in folds(b, h["src"]):
            for name, y, mask in [
                ("tap", hit, r >= 0),
                ("convert", won, hit),
                ("direct", won, r >= 0),
                ("soon", s["delay"] <= 256, r >= 0),
            ]:
                out[k + tag + name] = predict(x, y, np.flatnonzero(mask), tr, te[: int(h["size"])], r)
        print(tag, flush=True)
    np.savez(store("gate"), **out)


if __name__ == "__main__":
    main()
