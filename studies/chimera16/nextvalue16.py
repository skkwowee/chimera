"""Score second pairs, their roles, and a first-pair winner mixture over those roles."""

import numpy as np
import pandas as pd
from fallvalue16 import value_inputs
from flataudit16 import forecast
from history16 import OUT, development, folds, load_forecasts
from nextpair16 import I, roles, targets
from order16 import interval, score, weights
from scipy.special import expit
from sklearn.linear_model import LogisticRegression


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    valid, r, e, state, extra = value_inputs(d, h)
    a, b, second = targets(valid)
    np.testing.assert_array_equal(a, r)
    np.testing.assert_array_equal(b, e)
    role = np.where(second < 50, roles()[e, second.clip(max=49)], 4)
    np.testing.assert_array_equal(np.bincount(role[r < n]), [235, 301, 372, 244, 2201])
    sign = np.where(I < 5, 1.0, -1.0)
    z = np.concatenate(
        [
            np.broadcast_to(state[:, None], (len(d), 50, state.shape[1])),
            np.dstack([extra, extra * sign[None, :, None]]),
        ],
        2,
    )
    y = d.win.to_numpy()
    w = weights(dev)
    a, b = r[r < n], e[r < n]
    t = np.eye(51)[second[r < n]]
    obs = np.zeros((n, 50, 4))
    obs[a, b] = np.eye(5)[role[r < n], :4]
    rows = []
    for split in ("maps", "teams"):
        old = np.load(OUT / f"fallcredit-{split}-local.npz")
        joint = old["joint"].reshape(n, 50)
        centered = joint - old["uniform"].reshape(n, 50)
        pred = {}
        losses = {key: {} for key in ("second", "role", "chain")}
        for key in ("forward", "state", "rotate", "reverse"):
            cache = np.load(OUT / f"nextpair-{split}-{key}-local.npz")
            p = cache["prob"].astype(float)
            pred[key] = p
            diagnostic = cache["diagnostic"]
            np.testing.assert_allclose((diagnostic[:, :50, None] * np.eye(4)[roles()[b]]).sum(1), p[a, b], atol=1e-6)
            losses["second"][key] = ((diagnostic - t) ** 2).sum(1)
            diff = p[a, b] - obs[a, b]
            losses["role"][key] = (diff**2).sum(1) + diff.sum(1) ** 2
            diff = joint[..., None] * p - obs
            losses["chain"][key] = (diff**2).sum((1, 2)) + diff.sum((1, 2)) ** 2
        # Retain the projected second side and probability but replace within-side role shares.
        g = pred["forward"].reshape(n, 50, 2, 2)
        ref = pred["state"].reshape(n, 50, 2, 2)
        fixed = ref / ref.sum(3, keepdims=True).clip(min=1e-30) * g.sum(3, keepdims=True)
        np.testing.assert_allclose(fixed.sum(3), g.sum(3), atol=1e-8)
        pred["fixed"] = fixed.reshape(n, 50, 4)
        # Keep the new probability of any credited second kill but the old relative role probabilities.
        reference = pred["state"]
        pred["rate"] = (
            reference / reference.sum(2, keepdims=True).clip(min=1e-30) * pred["forward"].sum(2, keepdims=True)
        )
        np.testing.assert_allclose(pred["rate"].sum(2), pred["forward"].sum(2), atol=1e-8)
        forecasts = {}
        for mode, code in [("roles", np.eye(5)[:, :4]), ("side", np.eye(3)[[0, 0, 1, 1, 2], :2])]:
            v = np.full((n, 50, 5), np.nan)
            for _, _, tr, te in folds(d, split == "maps"):
                use = np.isin(r, tr)
                train = np.column_stack([z[r[use], e[use]], sign[e[use], None] * code[role[use]]])
                m = LogisticRegression(C=0.25, max_iter=400).fit(train, y[r[use]])
                beta = m.coef_[0]
                raw = z[te] @ beta[: z.shape[2]] + m.intercept_[0]
                v[te] = expit(raw[..., None] + sign[:, None] * (code @ beta[z.shape[2] :]))
            assert np.isfinite(v).all()
            if mode == "roles":
                role_values = v.copy()
            for key, p in pred.items():
                if mode == "side" and key != "forward":
                    continue
                value = v[:, :, 4] + ((v[:, :, :4] - v[:, :, 4, None]) * p).sum(2)
                for stage, mass in [("centered", centered), ("joint", joint)]:
                    base = old["base"] + (centered * old["value"]).sum(1)
                    q = np.clip(base + ((value - old["value"]) * mass).sum(1), 0, 1)
                    forecasts.setdefault(stage, {"incumbent": old["pred"]})[key if mode == "roles" else mode] = q
        flat = np.load(OUT / f"jointclock-{split}-local.npz")["flat"][:, :, 0]
        order = np.load(OUT / f"order-{split}-local.npz")
        counts = np.load(OUT / f"readyorder-{split}-local.npz")["counts"]
        flatbase = forecast(flat, valid[:n].reshape(n, 2, 25), counts, order, old["value"])
        flat *= np.minimum(1, (1 - counts[:, 7]) / flat.sum(1).clip(min=1e-30))[:, None]
        support = np.clip(old["pred"] + np.load(OUT / f"covervalue-{split}-support-local.npz")["change"].sum(1), 0, 1)
        for kind, base, mass in [
            ("increment", old["pred"], joint),
            ("flat", flatbase, flat),
            ("support", support, joint),
        ]:
            forecasts[kind] = {"baseline": base}
            if kind == "flat":
                forecasts[kind]["incumbent"] = old["pred"]
            for key, p in pred.items():
                change = ((p - pred["state"]) * (role_values[:, :, :4] - role_values[:, :, 4, None])).sum(2)
                if key != "state":
                    forecasts[kind][key] = np.clip(base + (change * mass).sum(1), 0, 1)
        for stage, candidates in forecasts.items():
            losses[stage] = {key: (q - y[:n]) ** 2 for key, q in candidates.items()}
        for task, loss in losses.items():
            frame = dev.iloc[a] if task in ("second", "role") else dev
            wt = weights(frame)
            for key, control in loss.items():
                if key == "forward":
                    continue
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        control=key,
                        brier=wt @ loss["forward"],
                        reference=wt @ control,
                        ece=score(forecasts[task]["forward"], y[:n], w)["ece"] if task in forecasts else np.nan,
                        **interval(frame, wt, control - loss["forward"]),
                    )
                )
    table = pd.DataFrame(rows)
    print(table[table.split == "maps"].to_string(index=False))
    table.to_csv(OUT / "nextvalue.csv", index=False)


if __name__ == "__main__":
    main()
