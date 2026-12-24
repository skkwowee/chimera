"""Combine window-specific duel forecasts using predicted timing only."""

from crocoiteeuclaseoxfordjudge16 import bundle, data, folds, forecasts, judge, pairs, read, store, weave


def main():
    b, *_ = data()
    a = read("data", weave)
    e, rev, *_ = pairs(a)
    pack = bundle()
    clock = read("clock", store)
    seed = read("seed", store)
    out = {}
    for k, _, _ in folds(b, a["src"]):
        early, late = forecasts(a, k, pack)
        p = early[e] + early[rev]
        q = late[e] + late[rev]
        out[k + "joint"] = seed[k + "joint"]
        out[k + "dial"] = (p * clock[k + "early"] + q * clock[k + "late"]) / (p + q)
        out[k + "reverse"] = (q * clock[k + "early"] + p * clock[k + "late"]) / (p + q)
    judge("dial", out, [("mixdial", "mixjoint"), ("mixdial", "mixreverse"), ("mixdial", "tartan")])


if __name__ == "__main__":
    main()
