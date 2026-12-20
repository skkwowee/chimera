"""Can spectator sound geometry improve advance contact calls?
Rows are all quiet windows. The second stage trains only on delayed events
and non-events without early discharge. Predictions always multiply both stages.
"""

import numpy as np
import pandas as pd
from competition16 import degrees
from gapcall16 import choose
from gaprace16 import design, fit
from history16 import OUT, development, folds, load_forecasts
from social16 import peer_index


def blocks(h, r, base):
    x = h[r, -1]
    side = np.arange(10) // 5
    live = x[:, :, 5] > 0
    valid = live[:, :, None] & live[:, None, :] & (side[:, None] != side)
    peer = peer_index(live)
    pos = x[:, :, :3]
    dist = np.linalg.norm(pos[:, None] - pos[:, :, None], axis=3)
    near = np.exp(-dist / 800) * valid
    speed = np.linalg.norm(pos[:, :, :2] - h[r, -2, :, :2], axis=2) / 125
    aim = np.exp(-degrees(x).transpose(0, 2, 1) / 20)
    z = np.load(OUT / "pastview-local.npz")
    field = valid & np.load(OUT / "sight-local.npy", mmap_mode="r")[r, -1].any(3) & z["view"][r, -1]
    cloud = field & z["smoke"][r, -1]
    blind = field & (z["flash"][r, -1, :, None] > 0)
    sound = np.load(OUT / "demosound-local.npz")
    events = sound["events"][r, :, :, 1]

    def count(v):
        return v.reshape(len(r), 2, -1).sum(2)

    def peak(v):
        return v.reshape(len(r), 2, -1).max(2)

    movement = np.c_[
        base,
        count((speed >= 0.4) & live) / 5,
        peak(speed[:, :, None] * near),
        count(near) / 5,
        peak(speed[:, None, :] * near),
        peak(aim * near * speed[:, :, None]),
    ]
    utility = np.c_[movement, peak(cloud), peak(blind), count((z["flash"][r, -1] > 0) & live) / 5]

    def reach(t):
        e = events[:, t]
        emit = live & (e[:, :, 0] > 0)
        w = e[:, :, 1, None, None] / 32
        listener = h[r, t, None, :, :3] * (1 - w) + h[r, t - 1, None, :, :3] * w
        inside = np.linalg.norm(listener - e[:, :, None, 3:], axis=3) <= e[:, :, 2, None]
        heard = inside & valid & emit[:, :, None]
        return emit, heard

    emit, now = reach(-1)
    _, prior = reach(-2)
    wrong = np.take_along_axis(now, peer[:, None, :], axis=2)
    assert np.array_equal(now.sum(2), wrong.sum(2))

    def cue(v):
        return np.c_[
            count(v.any(2)) / 5,
            count(v.any(1)) / 5,
            peak(v * aim),
            peak(v * speed[:, None, :]),
            peak(v * aim * speed[:, None, :]),
        ]

    raw = np.c_[
        utility,
        count(emit) / 5,
        peak(near * emit[:, :, None]),
        peak(aim * near * emit[:, :, None]),
        peak(near * (~emit[:, :, None])),
    ]
    return dict(
        base=base,
        movement=movement,
        utility=utility,
        emit=raw,
        simple=np.c_[base, cue(now)],
        repeat=np.c_[base, now.any((1, 2)), prior.any((1, 2)), now.any((1, 2)) & prior.any((1, 2))],
        masks=np.c_[base, peak(cloud), peak(blind)],
        actual=np.c_[raw, cue(now)],
        wrong=np.c_[raw, cue(wrong)],
        prior=np.c_[raw, cue(prior)],
    )


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    r, x, tick = design(h)
    models = blocks(h, r, x["forward"][::2, 1:])
    shots = np.load(OUT / "nextfire-local.npy")[r]
    first = np.where(shots > 0, shots, 193).min(1)
    quiet = first >= 64
    target = tick.min(1) <= 192
    use = r < n
    y = (target & quiet)[use]
    assert y.sum() == 771
    f = d.iloc[r[use]].reset_index(drop=True)
    rd = f.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    rows = []
    for split in ("teams", "maps"):
        pred = {key: np.full(len(r), np.nan) for key in models}
        for _, _, tr, te in folds(d, split == "maps"):
            assert not set(d.series.iloc[tr]) & set(d.series.iloc[te])
            a, b = np.isin(r, tr), np.isin(r, te)
            if not b.any():
                continue
            for key, v in models.items():
                pred[key][b] = fit(v, quiet, a, b) * fit(v, target, a & quiet, b)
        assert all(np.array_equal(np.isfinite(p), use) for p in pred.values())
        pred = {key: p[use] for key, p in pred.items()}
        np.testing.assert_allclose(
            pred["base"], np.load(OUT / f"gaplong-{split}-either-local.npz")["short_gate"].ravel()
        )
        np.savez(OUT / f"gaplisten-{split}-local.npz", r=r[use], **pred)
        for key, ctrl in [
            ("base", "base"),
            ("movement", "base"),
            ("utility", "movement"),
            ("emit", "utility"),
            ("actual", "emit"),
            ("wrong", "emit"),
            ("prior", "emit"),
            ("actual", "wrong"),
            ("actual", "prior"),
            ("actual", "base"),
            ("simple", "base"),
            ("repeat", "base"),
            ("masks", "base"),
        ]:
            p = pred[key]
            delta = (pred[ctrl] - y) ** 2 - (p - y) ** 2
            by = pd.Series(delta).groupby(f.series.to_numpy()).agg(["sum", "size"])
            sums = by.to_numpy()[np.random.default_rng(16).integers(len(by), size=(5000, len(by)))].sum(1)
            lo, hi = np.quantile(sums[:, 0] / sums[:, 1], [0.025, 0.975])
            calls = choose(rd, f.seconds.to_numpy(), p >= 0.2)
            good = calls[y[calls]]
            rows.append(
                dict(
                    split=split,
                    model=key,
                    control=ctrl,
                    brier=np.mean((p - y) ** 2),
                    gain=delta.mean(),
                    lower=lo,
                    upper=hi,
                    calls=len(calls),
                    coverage=len(calls) / len(np.unique(rd)),
                    hits=len(good),
                    false_calls=len(calls) - len(good),
                    early=(~quiet[use][calls]).sum(),
                    forecast=p[calls].mean(),
                    rate=y[calls].mean(),
                    lead=np.median(first[use][good]) / 64,
                )
            )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "gaplisten.csv", index=False)
    print(out.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
