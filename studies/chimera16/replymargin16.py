"""Test preplant manpower, HP advantage and surviving damage as distinct signals."""

import numpy as np
import pandas as pd
from history16 import OUT, development, folds, load_forecasts
from order16 import interval, score, weights
from sklearn.linear_model import LogisticRegression


def design(d, h):
    state = h[:, -1]
    hp = h[:, :, :, 5].clip(0, 100)
    live = hp > 0

    def sides(a):
        return a.reshape(len(h), 2, 5).sum(2)

    now = live[:, -1]
    players = sides(now)
    health = sides(hp[:, -1]) / 100
    armor = sides(state[:, :, 6] * now) / 100
    gear = sides(state[:, :, 7] * now) / 5000
    clock = d.seconds.to_numpy() / 100
    common = np.c_[players, health, armor, gear, clock, clock**2, (players == 1), players * clock[:, None]]
    margin = players[:, 0] - players[:, 1]
    diff = health[:, 0] - health[:, 1]
    # Compare leadership that survives up to five seconds with recent changes.
    earlier = sides(live[:, -11])
    kept = (earlier[:, 0] - earlier[:, 1]) == margin

    def cross(direction):
        lead = np.stack([margin == 1, margin == -1, margin == 0], 1)
        agree = (direction * margin > 0)[:, None]
        return np.c_[lead, lead * agree, lead * kept[:, None], lead * agree * kept[:, None]]

    injured = now & (hp[:, -1] < 100)
    chip = injured.any(1)
    fresh = (now & (hp[:, -11] > hp[:, -1])).any(1)
    equal = margin == 0
    wounds = np.c_[chip, chip * equal, chip * clock, fresh, fresh * equal, fresh * clock]
    balance = cross(diff)
    return dict(
        base=common,
        lead=np.c_[common, balance],
        gear=np.c_[common, cross(gear[:, 0] - gear[:, 1])],
        damage=np.c_[common, wounds],
        both=np.c_[common, balance, wounds],
        status=np.c_[common, chip],
        signed=np.c_[common, sides(injured), sides(injured) * clock[:, None]],
    )


def main():
    dev = load_forecasts()[0]
    d, h, _, _ = development()
    n = len(dev)
    pre = h[:, -1, 0, 13] == 0
    y = d.win.to_numpy()
    fields = design(d, h)
    rows = []
    for split in ("teams", "maps"):
        raw = {k: np.zeros(n) for k in fields}
        for _, _, tr, te in folds(d, split == "maps"):
            a = tr[pre[tr]]
            b = te[pre[te]]
            if not len(b):
                continue
            for key, x in fields.items():
                model = LogisticRegression(C=0.25, max_iter=500).fit(x[a], y[a])
                raw[key][b] = model.predict_proba(x[b])[:, 1]
        base = np.load(OUT / f"forkmix-{split}-local.npz")["both"]
        p = {k: np.clip(base + 0.5 * (v - raw["base"]), 0, 1) for k, v in raw.items()}
        for scope, idx in [("all", np.arange(n)), ("pre", np.flatnonzero(pre[:n]))]:
            f = dev.iloc[idx]
            w = weights(f)
            for control, key in [("base", k) for k in p if k != "base"] + [
                ("gear", "lead"),
                ("status", "damage"),
                ("lead", "both"),
            ]:
                u = (p[control][idx] - y[idx]) ** 2
                v = (p[key][idx] - y[idx]) ** 2
                rows.append(
                    dict(
                        split=split,
                        scope=scope,
                        control=control,
                        model=key,
                        windows=len(idx),
                        reference=w @ u,
                        brier=w @ v,
                        ece=score(p[key][idx], y[idx], w)["ece"],
                        **interval(f, w, u - v),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "replymargin.csv", index=False)


if __name__ == "__main__":
    main()
