"""Kosmochlor. Who responds if a killing shot is answered?

Separate the probability of a named reply from its allocation
over the victim's other living teammates. Preserve Cover's exact
mass for every possible killer. Uniform admits all such teammates.
Aim weights them by range-adjusted alignment through unflashed
open probes. Lag uses the initial alignment. Rotate swaps Cover
scores with the next available teammate. Reverse uses the same
model's forecast of the opposing finisher dying to each candidate
by the initial deadline. It has a shorter horizon than the reply.
Compare the full named path plus a residual on all live victims.
Also evaluate the conditional distribution given a true named
reply and the identity of the killer, separating cases with
at least two possible respondents. These conditional ranks are
diagnostics only. All estimates from development spectator data.
"""

import numpy as np
import pandas as pd
from kosmochlorscore16 import (
    FILE,
    OPP,
    OTHER,
    OUT,
    assess_one,
    bank,
    development,
    labels,
    loadkit,
    models,
    read,
    support,
)
from omphacitemodel16 import local, signals


def normalize(v):
    return v / v.sum(-1, keepdims=True).clip(1.0e-30)


def ready(z, m):
    live = z["state"][np.arange(len(m))[:, None], local(z), 5][m] > 0
    mask = live[:, 5 * (np.arange(10) // 5)[:, None] + np.arange(5)][:, :, None, :] & OTHER
    s = signals(z, bank(z), loadkit(z), "focus")

    def reverse(v):
        return np.concatenate([v[:, 5:].transpose(0, 2, 1), v[:, :5].transpose(0, 2, 1)], 1)

    aim = reverse(0.04 + s["on"] + 0.25 * s["screen"] + 0.4 * s["near"])
    return (
        live,
        mask,
        dict(
            uniform=normalize(mask.astype(float)),
            aim=normalize(aim[m][:, OPP] * mask),
            lag=normalize(aim[z["anchor"][m]][:, OPP] * mask),
        ),
    )


def estimate(raw, mask, controls):
    q = raw["cover"]
    joint = q[:, :, 36:].reshape(-1, 10, 5, 6)[..., :5].astype(float)
    total = joint.sum(-1, keepdims=True)
    p = {k: normalize(v[:, :, 36:].reshape(-1, 10, 5, 6)[..., :5].astype(float)) for k, v in raw.items()}
    other = q[:, :, 10:20].reshape(-1, 10, 5, 2).sum(3)[:, OPP]
    p["reverse"] = normalize(other * mask)
    for k, v in controls.items():
        p[k] = np.broadcast_to(v, joint.shape)
    order = (np.arange(5)[:, None] + np.arange(1, 6)) % 5
    donor = (np.arange(5) + mask[..., order].argmax(-1) + 1) % 5
    p["rotate"] = np.take_along_axis(p["cover"], donor, axis=-1) * mask
    out = {k: v * total for k, v in p.items()}
    for v in out.values():
        np.testing.assert_allclose(v.sum(-1, keepdims=True), total, atol=1e-6)
        assert (v * (~mask)).max() < 1e-6
    np.testing.assert_allclose(out["cover"], joint, atol=1e-7)
    return out, p


def main():
    z = read()
    m = z["dt"] == 16
    fr = development()[0].iloc[z["r"][m]].reset_index(drop=True)
    live, mask, controls = ready(z, m)
    y, r, lag, reply = labels(z)
    answer = r[m, :, :, :5]
    i, j, k, l = np.where(answer > 0)
    assert mask[i, j, 0, l].all()
    cnt = mask.sum(-1)[i, j, 0]
    a = support(z, m)
    delay = reply[m][i, j, k] - lag[m][i, j, k]
    sec = a["ready"][i, j, k, l]
    later = a["pending"][i, j, k, l]
    print(
        "named",
        len(i),
        "multiple",
        sum(cnt > 1),
        "armed",
        sec.sum(),
        "forming",
        (later & ~sec).sum(),
        "delay",
        np.median(delay),
    )
    rows = []

    def complete(v):
        x = v[live].reshape(live.sum(), 25)
        return np.c_[x, 1 - x.sum(1)]

    ix = np.where(live)[0]
    for s in ("strict", "teams", "maps"):
        raw = models(FILE, z, m, s)
        out, p = estimate(raw, mask, controls)
        assess_one(
            rows,
            dict(r=z["r"][m][ix]),
            fr.iloc[ix].reset_index(drop=True),
            s,
            np.ones(len(ix), bool),
            "live",
            "paths",
            complete(answer),
            {k: complete(v) for k, v in out.items()},
            "cover",
        )
        per = {k_: v[i, j, k] for k_, v in p.items()}
        for v in per.values():
            np.testing.assert_allclose(v.sum(1), 1, atol=1e-6)
        one = np.eye(5)[l]
        # Fractional credit for ties.
        acc = {}
        for key, v in per.items():
            best = v == v.max(1, keepdims=True)
            acc[key] = (best * one).sum(1) / best.sum(1)
        for tag, h in (
            ("all", cnt >= 1),
            ("choice", cnt >= 2),
            ("three", cnt >= 3),
            ("early", (cnt >= 2) & (delay <= 32)),
            ("late", (cnt >= 2) & (delay > 32)),
            ("open", (cnt >= 2) & a["ready"][i, j, k].any(1)),
            ("closed", (cnt >= 2) & ~a["ready"][i, j, k].any(1)),
        ):
            if h.sum() < 5:
                continue
            assess_one(
                rows, dict(r=z["r"][m][i]), fr.iloc[i].reset_index(drop=True), s, h, tag, "who", one, per, "cover"
            )
            for key, v in per.items():
                rows.append(
                    dict(
                        split=s,
                        scope="rank",
                        task=tag,
                        model=key,
                        n=h.sum(),
                        forecast=v[h].max(1).mean(),
                        observed=acc[key][h].mean(),
                        armed=sec[h].sum(),
                        delay=np.median(delay[h]) / 64,
                    )
                )
        print(s, {k: round(float(v[cnt >= 2].mean()), 4) for k, v in acc.items()}, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "kosmochlorname.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
