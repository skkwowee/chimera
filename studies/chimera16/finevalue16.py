"""Hold duel direction fixed, then isolate victim identity from changes in side probability."""

import numpy as np
import pandas as pd
from angleloss16 import side, victims
from history16 import OUT, development, folds, load_forecasts
from order16 import context, interval, score, weights
from replyedge16 import I, J, labels
from sklearn.linear_model import LogisticRegression


def values(d, h, split, y, n):
    state = context(d, h)[0]
    live = h[:, -1, :, 5] > 0
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")[:, -1]
    kit = np.load(OUT / "kits-local.npy")[:, -1]
    actor = np.dstack(
        [h[:, -1, :, 5] / 100, h[:, -1, :, 7] / 5000, kit, inv[:, :, 0], inv[:, :, 1:6].sum(2) / 4, inv[:, :, 6]]
    )
    avg = (actor * live[..., None]).reshape(len(d), 2, 5, -1).sum(2) / live.reshape(len(d), 2, 5).sum(2).clip(min=1)[
        ..., None
    ]
    team = np.arange(10) // 5
    rel = (actor - avg[:, team]) * np.where(team == 0, -1, 1)[None, :, None]
    actual = np.einsum("ni,nij->nj", y[:, :10], rel)
    x = np.c_[state, side(y), actual]
    pred = np.full((n, 11), np.nan)
    for _, _, tr, te in folds(d, split == "maps"):
        if not len(te):
            continue
        model = LogisticRegression(C=0.25, max_iter=300).fit(x[tr], d.win.to_numpy()[tr])
        for j in range(11):
            col = 0 if j == 10 else 2 - j // 5
            person = rel[te, j] if j < 10 else np.zeros_like(actual[te])
            pred[te, j] = model.predict_proba(np.c_[state[te], np.tile(np.eye(3)[col], (len(te), 1)), person])[:, 1]
    assert np.isfinite(pred).all()
    return pred


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    w = weights(dev)
    pair = labels(h[:, -1, :, 5] > 0)[0].astype(float)
    y = victims(pair)
    rev = J[:25] * 5 + I[:25]
    rows = []
    for split in ("maps", "teams"):
        old = np.load(OUT / f"replyduel-{split}-local.npz")
        orig = old["duel"]
        pr = orig[:, :25] / (orig[:, :25] + orig[:, rev]).clip(min=1e-30)
        alt = dict(duel=orig)
        for k, z in np.load(OUT / f"fineedge-{split}-local.npz").items():
            mass = z[:, :25] + z[:, rev]
            q = z.copy()
            q[:, :25] = mass * pr
            q[:, rev] = mass * (1 - pr)
            assert np.isfinite(q).all()
            np.testing.assert_allclose(q.sum(1), 1, atol=1e-6)
            alt[k] = q
        ref = np.load(OUT / f"forkmix-{split}-local.npz")["both"]
        value = values(d, h, split, y, n)
        for model, control in [
            ("eighth", "duel"),
            ("eighth", "half"),
            ("eighth", "reverse"),
            ("both", "half"),
            ("both", "duel"),
        ]:
            a, b = alt[control], alt[model]
            u, v = victims(a), victims(b)
            fixed = u.copy()
            for s in (slice(0, 5), slice(5, 10)):
                fixed[:, s] = v[:, s] / v[:, s].sum(1, keepdims=True).clip(min=1e-30) * u[:, s].sum(1, keepdims=True)
            np.testing.assert_allclose(side(fixed), side(u), atol=1e-6)
            effects = dict(
                side=((side(v) - side(u)) * old["value"]).sum(1),
                identity=((fixed - u) * value).sum(1),
                full=((v - u) * value).sum(1),
            )
            tasks = [("pair", pair[:n], a, b), ("victim", y[:n], u, v), ("fixed", y[:n], u, fixed)]
            tasks.extend((k, dev.win.to_numpy(), ref, (ref + 0.5 * delta).clip(0, 1)) for k, delta in effects.items())
            for task, t, p, q in tasks:
                loss = (p - t) ** 2
                new = (q - t) ** 2
                if t.ndim == 2:
                    loss, new = loss.sum(1), new.sum(1)
                rows.append(
                    dict(
                        split=split,
                        model=model,
                        control=control,
                        task=task,
                        baseline=w @ loss,
                        brier=w @ new,
                        ece=score(q, t, w)["ece"] if t.ndim == 1 else np.nan,
                        **interval(dev, w, loss - new),
                    )
                )
        pd.DataFrame(rows).to_csv(OUT / "finevalue.csv", index=False)


if __name__ == "__main__":
    main()
