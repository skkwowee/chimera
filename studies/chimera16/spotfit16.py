"""Transport training-only elimination odds coefficients into the fixed first-loss mixture."""

import sys

import numpy as np
import pandas as pd
from history16 import DEST, OUT, development, folds, load_forecasts
from reliability16 import score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

# isort: split
from firstweight15 import interval
from swing15 import weights


def design(d, h, r):
    x = h[:, -1]
    live = x[..., 5] > 0
    s = np.load(OUT / "spots-local.npy", mmap_mode="r")
    link = s[:, -1]
    seen = link.any(1)
    reverse = link.transpose(0, 2, 1)
    mutual = (link & reverse).any(1)
    assert not (mutual & ~seen).any()
    targetflag = np.load(DEST / "observed_local.npy", mmap_mode="r")[:, -1, :, 0] > 0
    ids = np.arange(10)
    valid = live[:, None, :] & (ids[:, None] // 5 != ids // 5)
    diff = x[:, None, :, :3] - x[:, :, None, :3]
    dist = np.linalg.norm(diff, axis=-1)
    yaw, pitch = np.deg2rad(x[..., 3:5]).transpose(2, 0, 1)
    facing = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], -1)
    dot = (facing[:, :, None] * diff).sum(-1) / dist.clip(min=1)
    aim = dot.transpose(0, 2, 1)
    near = np.exp(-dist / 600)
    hit = np.load(DEST / "contact_local.npy", mmap_mode="r")[:, -4:].any(1)
    fields = [
        x[..., 5],
        x[..., 6],
        x[..., 7],
        x[..., 13],
        ids >= 5,
        d.seconds.to_numpy()[:, None],
        valid.sum(2),
        live.sum(1)[:, None],
        hit.sum(1),
        hit.sum(2),
        h[:, -5, :, 5] - x[..., 5],
        np.linalg.norm(x[..., :3] - h[:, -3, :, :3], axis=2),
        *r[:, -1].transpose(2, 0, 1),
    ]
    for value in (near, aim, dot, near * np.exp(20 * (aim - 1)), near * np.exp(20 * (dot - 1))):
        fields.append(np.where(valid, value, -1).max(2))
    context = np.stack(np.broadcast_arrays(*fields), -1).astype(float)
    signals = dict(
        flag=targetflag[..., None],
        live=seen[..., None],
        any_return=np.stack([seen & ~link.any(2), seen & link.any(2)], -1),
        direction=np.stack([seen & ~mutual, mutual], -1),
        timing=np.stack([seen, mutual, seen & s[:, -2].any(1), seen & (link.sum(1) > 1)], -1),
    )
    return context, signals, live


def history_signals(signals, live):
    from social16 import peer_index

    spots = np.load(OUT / "spots-local.npy", mmap_mode="r")[:, -5:]
    seen = spots.any(2)
    current = seen[:, -1]
    flag = signals["flag"][..., 0]
    recent = ~current & seen[:, -2] & live
    older = ~current & ~recent & seen[:, :-2].any(1) & live
    residual = flag & ~current & live
    assert not (current & ~flag).any()
    timing = signals["timing"]
    extra = np.stack([residual, recent, older], -1)
    idx = peer_index(live & ~current)
    rotated = np.take_along_axis(extra, idx[..., None], axis=1)
    np.testing.assert_array_equal(extra.reshape(-1, 2, 5, 3).sum(2), rotated.reshape(-1, 2, 5, 3).sum(2))
    return dict(
        timing=timing,
        residual=np.dstack([timing, residual]),
        expired=np.dstack([timing, recent, older]),
        combined=np.dstack([timing, extra]),
        rotated=np.dstack([timing, rotated]),
    )


def main():
    historical = "--history" in sys.argv
    cover = "--spothelp" in sys.argv
    profile = "spothelp" if cover else "spotpast" if historical else "spotfit"
    d, h, r, _ = development()
    dev, _, _ = load_forecasts()
    n = len(dev)
    context, signals, live = design(d, h, r)
    if historical:
        signals = history_signals(signals, live)
    if cover:
        from spothelp16 import support

        signals = support(signals, live, h)
    dead = np.load(OUT / "outcomes-local.npz")["when"] > 0
    y = dev.win.to_numpy(float)
    w = weights(dev)
    rows = []
    coeff = []
    for split in ("teams", "maps"):
        raw = np.load(OUT / f"full-{split}-events.npz")["person"].astype(float)
        race = raw[..., 21] * live[:n]
        none = raw[:, :, 0, 22]
        base = (race * raw[..., 23]).sum(2) + none * raw[:, :, 0, 24]
        inc = np.load(OUT / f"rebuild-{split}-local.npz")["mix_now"].astype(float)
        early = np.load(OUT / f"zoneodds-{split}-local.npz")["plant"]
        late = np.load(OUT / f"converge-{split}-local.npz")["mix_event"]
        phase = np.where(h[:n, -1, 0, 13] > 0, late, early)
        fixed = np.load(OUT / f"spotpath-{split}-local.npz")["both"]
        pred = dict(inc=inc, phase=phase, fixed=np.clip(phase + fixed, 0, 1))
        factors = {k: np.full((n, 10), np.nan) for k in signals}
        for _f, _name, tr, te in folds(d, split == "maps"):
            mask = live[tr]
            x = StandardScaler().fit_transform(context[tr][mask])
            for key, z in signals.items():
                model = LogisticRegression(C=0.1, max_iter=300).fit(np.column_stack([x, z[tr][mask]]), dead[tr][mask])
                beta = model.coef_[0, -z.shape[-1] :]
                factors[key][te] = np.exp(z[te] @ beta)
                for j, b in enumerate(beta):
                    coeff.append(dict(split=split, recipe=key, channel=j, odds=np.exp(b)))
        for key, factor in factors.items():
            assert np.isfinite(factor).all()
            first = race * factor
            adjusted = ((first * raw[..., 23]).sum(2) + none * raw[:, :, 0, 24]) / (first.sum(2) + none)
            delta = (adjusted - base).mean(0)
            quiet = (factor == 1).all(1)
            assert abs(delta[quiet]).max() < 1e-6
            delta[quiet] = 0
            pred[key] = np.clip(phase + delta, 0, 1)
        np.savez(OUT / f"{profile}-{split}-local.npz", **pred)
        controls = (
            ("inc", "timing", "residual", "rotated")
            if historical
            else ("inc", "phase", "fixed", "live", "any_return", "direction")
        )
        if cover:
            controls = ("inc", "timing", "shared", "rotated")
        for key in signals:
            for control in controls:
                if control == key:
                    continue
                old = (pred[control] - y) ** 2
                p = pred[key]
                rows.append(
                    dict(
                        split=split,
                        recipe=key,
                        control=control,
                        changed=int((p != phase).sum()),
                        reference=w @ old,
                        **score(p, y, w),
                        **interval(dev, w, old - (p - y) ** 2),
                    )
                )
    t = pd.DataFrame(rows)
    np.testing.assert_allclose(t.reference - t.brier, t.gain, atol=1e-12)
    t.to_csv(OUT / f"{profile}.csv", index=False)
    c = pd.DataFrame(coeff).groupby(["split", "recipe", "channel"]).odds.agg(["min", "median", "max"])
    c.to_csv(OUT / ("helpcoeff.csv" if cover else "pastcoeff.csv" if historical else "spotcoeff.csv"))
    print(c.round(3))
    print(
        t[t.control.isin(["timing", "residual", "rotated"] if historical or cover else ["phase", "live", "fixed"])][
            ["split", "recipe", "control", "changed", "brier", "ece", "gain", "lower", "upper", "improved"]
        ]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
