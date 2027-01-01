"""Joint delay and damage pair prediction, retaining early competing hits."""

from functools import partial

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from worldrelayduo16 import OUT, choose, degrees, evaluate, read, run


def motion(
    d,
    lead,
    clock,
    pose,
    helpers,
    others,
    r,
    idx,
    edge,
    when,
    count,
    truth,
    end,
    x,
    series,
    sample,
    *,
    calibrate=None,
    transfer=None,
):
    z = read()
    src = d.source_row.to_numpy()[r]
    now = pose[r]
    ix = np.searchsorted(z["off"], 8 + lead[r] + clock, side="right") - 1
    np.testing.assert_array_equal(now, z["x"][src, ix])
    dt = z["off"][ix] - z["off"][ix - 1]
    assert (dt > 0).all()
    delta = now[:, :, :5] - z["x"][src, ix - 1, :, :5]
    delta[:, :, 3] = (delta[:, :, 3] + 180) % 360 - 180
    delta = delta * (8 / dt[:, None, None])
    n = len(r)
    ix = (np.arange(n)[:, None, None], idx[1], idx[2])
    rev = (ix[0], ix[2], ix[1])

    def project(change):
        pos = now.copy()
        pos[:, :, :3] += change[:, :, :3]
        turn = now.copy()
        turn[:, :, 3:5] += np.clip(change[:, :, 3:5], -45, 45)
        turn[:, :, 4] = turn[:, :, 4].clip(-89, 89)
        direction = now[:, None, :, :3] - now[:, :, None, :3]
        unit = direction / np.linalg.norm(direction, axis=-1, keepdims=True).clip(min=1)
        approach = (unit * change[:, :, None, :3]).sum(-1) / 32
        speed = np.linalg.norm(change[:, :, :3], axis=-1) / 32
        moved = np.exp(-degrees(pos) / 16)
        turned = np.exp(-degrees(turn) / 16)
        return np.stack(
            [
                approach[ix],
                approach[rev],
                np.broadcast_to(speed[ix[0], ix[1]], edge.shape),
                np.broadcast_to(speed[ix[0], ix[2]], edge.shape),
                moved[ix],
                moved[rev],
                turned[ix],
                turned[rev],
            ],
            axis=-1,
        )

    def swap(mask):
        peer = rotate(mask[r])
        return project(np.where(mask[r, :, None], delta[np.arange(n)[:, None], peer], delta))

    joint = np.concatenate([x, project(delta), swap(others), swap(helpers)], axis=-1).reshape(n, 16, -1)
    early = when < 16
    nohit = count == 0
    tie = count > 1
    y = np.c_[
        truth[:, :16] & early[:, None],
        truth[:, :16] & ~early[:, None],
        early & tie,
        ~early & tie,
        nohit & (end[r] < 64),
        nohit & (end[r] >= 64),
    ]
    live = edge.reshape(n, 16)
    valid = np.c_[live, live, np.ones((n, 4), bool)]
    assert y.sum() == n and valid[y].all()
    print("early late ties exit quiet", y[:, :16].sum(), y[:, 16:32].sum(), y[:, 32:].sum(0), flush=True)
    k = joint.shape[-1]
    design = np.zeros((n, 36, 2 * k + 6), np.float32)
    design[:, :16, :k] = joint
    design[:, 16:32, k : 2 * k] = joint
    design[:, :16, -6] = 1
    design[:, 16:32, -5] = 1
    design[:, 32:, -4:] = 4 * np.eye(4)
    models = ["current", "static", "move", "turn", "swap_attacker", "swap_helper"]
    mask = np.zeros((len(models), k))
    b = x.shape[-1]
    mask[:, :b] = 1
    for h, (lo, hi) in enumerate([(0, 8), (0, 0), (0, 6), (6, 8), (8, 16), (16, 24)]):
        mask[h, b + lo : b + hi] = 1
    masks = np.c_[mask, mask, np.ones((len(mask), 6))]
    groups = np.unique(d.key.to_numpy()[r], return_inverse=True)[1]
    wt = 1 / np.bincount(groups)[groups]
    if transfer is not None:
        return transfer(
            d.iloc[r].reset_index(drop=True),
            now,
            helpers[r],
            others[r],
            joint[:, :, : b + 8],
            live,
            y,
            wt,
            series,
            sample,
            z,
            src,
            lead[r] + clock,
        )
    if calibrate is not None:
        return calibrate(design, valid, y, wt, masks[:2], groups, when, series, sample)
    names = d.pair.iloc[r].str.split("|", regex=False)
    rows = []
    for split, fold in [
        ("series", series % 5),
        ("maps", np.unique(d["map"].to_numpy()[r], return_inverse=True)[1]),
        ("teams", np.unique(d.pair.to_numpy()[r], return_inverse=True)[1]),
    ]:
        folds = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(series, series[te])
            if split == "teams":
                tr &= names.map(set(names[te].explode()).isdisjoint).to_numpy()
            assert tr.any() and not np.isin(series[tr], series[te]).any()
            folds.append((tr, te))
        pred = choose(design, valid, np.ones(n, bool), y, wt, folds, masks)
        late = pred[:, :, 16:32]
        target = y[:, 16:32]

        def boot(value):
            return np.bincount(series, weights=wt * value, minlength=sample.shape[1])[sample].sum(1)

        for mode, probs in [
            ("raw", late),
            ("fixed_mass", late / late.sum(2, keepdims=True) * late[0].sum(1, keepdims=True)),
        ]:
            loss = ((target - probs) ** 2).sum(2)
            for h, name in enumerate(models):
                delta_loss = loss[h] - loss[0]
                lo, hi = np.quantile(boot(delta_loss) / boot(1), [0.025, 0.975])
                best = probs[h].argmax(1)
                prob = probs[h, np.arange(n), best]
                correct = target[np.arange(n), best]
                calls = prob >= 0.15
                hits = correct & calls
                rows.append(
                    dict(
                        split=split,
                        mode=mode,
                        model=name,
                        n=n,
                        late=target.sum(),
                        brier=np.average(loss[h], weights=wt),
                        delta=np.average(delta_loss, weights=wt),
                        low=lo,
                        high=hi,
                        correct=correct.sum(),
                        calls=calls.sum(),
                        expected=prob[calls].sum(),
                        hits=hits.sum(),
                        lead=np.median(when[hits]) if hits.any() else np.nan,
                    )
                )
    out = pd.DataFrame(rows)
    print(out.query("split=='series' or mode=='raw'").to_string(index=False))
    out.to_csv(OUT / "worldrelaypace16_scores.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run(partial(evaluate, delayed=motion))
