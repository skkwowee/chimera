"""Retrospective orientation toward newly stepping enemies, including out-of-range controls."""

import numpy as np
import pandas as pd
from firstrike16 import I, J
from history16 import OUT, development, load_forecasts


def observations(dev, h, events):
    x = h[:, -9:]
    live = x[..., 5] > 0
    view = np.load(OUT / "pastview-local.npz")["possible"][: len(dev)]
    steps = events[:, :, :, 1, :]
    sound = steps[..., 0] > 0
    gun = np.load(OUT / "fireclock-local.npz")["counts"][: len(dev)]
    frames = []
    for t in (5, 6, 7):
        # One second without a step by this source. No sampled sight either way.
        onset = sound[:, t - 1] & ~sound[:, t - 3 : t - 1].any(1)
        eligible = live[:, t, I] & live[:, t, J] & onset[:, J]
        seen = view[:, t - 2 : t + 1].any(1)
        r, k = np.where(eligible & ~seen[:, I, J] & ~seen[:, J, I])
        i, j = I[k], J[k]
        ev = steps[r, t - 1, j]
        f = ev[:, 1, None] / 32
        listener = (1 - f) * x[r, t, i, :3] + f * x[r, t - 1, i, :3]
        delta = ev[:, 3:] - listener
        dist = np.linalg.norm(delta, axis=1)
        unit = delta / dist[:, None].clip(min=1)

        def angle(at, r=r, i=i, unit=unit):
            yaw, pitch = np.deg2rad(x[r, at, i, 3:5]).T
            direction = np.column_stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)])
            return np.rad2deg(np.arccos((unit * direction).sum(1).clip(-1, 1)))

        start = angle(t)
        post = start - angle(t + 1)
        prior = angle(t - 2) - angle(t - 1)
        quiet = ~gun[r, t - 5 : t - 3, j].any(1) & ~gun[r, t - 5 : t - 3, i].any(1)
        concealed = ~view[r, t + 1, i, j] & ~view[r, t + 1, j, i]
        frames.append(
            pd.DataFrame(
                dict(
                    window=r,
                    series=dev.series.to_numpy()[r],
                    slot=i,
                    source=j,
                    radius=ev[:, 2],
                    distance=dist,
                    offset=dist - ev[:, 2],
                    start=start,
                    prior=prior,
                    post=post,
                    quiet=quiet,
                    hidden=concealed,
                    survive=live[r, t + 1, i],
                )
            )
        )
    data = pd.concat(frames, ignore_index=True)
    return data


def summarize(data):
    rows = []
    for name, mask in [
        ("all", data.radius > 0),
        ("quiet", data.quiet),
        ("quiet_hidden", data.quiet & data.hidden),
        ("off_axis", data.quiet & data.hidden & data.start.between(20, 120)),
    ]:
        for width in (100, 250, 500, 1100):
            for inside in (True, False):
                a = data[mask & (data.radius > 0) & (data.offset.abs() <= width) & ((data.offset <= 0) == inside)]
                b = a[a.survive]
                diff = b.post - b.prior
                by = diff.groupby(b.series).mean()
                rows.append(
                    dict(
                        group=name,
                        width=width,
                        inside=inside,
                        pairs=len(b),
                        lost=len(a) - len(b),
                        windows=b.window.nunique(),
                        series=len(by),
                        positive=(by > 0).sum(),
                        prior=b.prior.mean(),
                        post=b.post.mean(),
                        adjusted=diff.mean(),
                        turn10=(b.post >= 10).mean(),
                        prior10=(b.prior >= 10).mean(),
                    )
                )
    return pd.DataFrame(rows)


def threshold(data):
    """Local linear contrasts, exploratory series-cluster bootstrap."""
    rng = np.random.default_rng(1616)
    rows = []
    for name, sub in [("quiet", data.quiet), ("quiet_hidden", data.quiet & data.hidden)]:
        d = data[sub & data.survive & (data.radius == 1100)]
        for cutoff in (800, 1100, 1400):
            for width in (150, 300):
                a = d[(d.distance - cutoff).abs() <= width]
                z = (a.distance.to_numpy() - cutoff) / width
                inside = (z <= 0).astype(float)
                start = a.start.to_numpy() / 180
                x = np.column_stack([np.ones(len(z)), inside, z, z * inside, start, start**2])
                y = np.column_stack([a.post, a.prior, (a.post >= 10).astype(float) - (a.prior >= 10).astype(float)])
                blocks = [(x[k].T @ x[k], x[k].T @ y[k]) for k in a.groupby("series").indices.values()]
                m = len(blocks)
                wt = np.vstack([np.ones(m), rng.multinomial(m, np.ones(m) / m, size=2000)])
                lhs = np.einsum("bs,sij->bij", wt, np.stack([b[0] for b in blocks]))
                rhs = np.einsum("bs,sij->bij", wt, np.stack([b[1] for b in blocks]))
                coef = np.linalg.solve(lhs, rhs)[:, 1]
                change = coef[:, 0] - coef[:, 1]
                lo, hi = np.quantile(change[1:], [0.025, 0.975])
                rows.append(
                    dict(
                        group=name,
                        cutoff=cutoff,
                        width=width,
                        pairs=len(a),
                        series=m,
                        post=coef[0, 0],
                        prior=coef[0, 1],
                        change=change[0],
                        lower=lo,
                        upper=hi,
                        turn10=coef[0, 2],
                    )
                )
    return pd.DataFrame(rows)


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    raw = np.load(OUT / "demosound-local.npz")
    ev = raw["events"][:n]
    assert np.isfinite(ev).all()
    assert ((ev[..., 1] >= 0) & (ev[..., 1] < 32)).all()
    print("available", raw["available"][:n].sum(), "of", n)
    print("nonstep and step counts", ev[..., 0].sum((0, 1, 2)))
    step = ev[:, :, :, 1]
    print("step radii", np.unique(step[..., 2][step[..., 0] > 0], return_counts=True))
    data = observations(dev, h[:n], ev)
    out = summarize(data)
    jumps = threshold(data)
    jumps.to_csv(OUT / "stepthreshold.csv", index=False)
    print(jumps.round(3).to_string(index=False))
    out.to_csv(OUT / "stepresponse.csv", index=False)
    print(out[out.width == 250].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
