"""Audit interval labels and score path training and one-player history substitutions."""

import sys

import numpy as np
import pandas as pd
import torch
from candidate15 import construct
from paths15 import MODES, SEEDS, Encoder, build, hazard, pathloss
from sixscene15 import update
from swing15 import DEST, load_forecasts, weights


def check():
    torch.manual_seed(1515)
    logits = torch.randn(21, 20, requires_grad=True)
    loss, p = hazard(logits, torch.arange(21))
    torch.testing.assert_close(p.exp().sum(1), torch.ones(21))
    loss.backward()
    assert torch.isfinite(logits.grad).all()
    assert hazard(logits, torch.full((21,), -1))[0] == 0
    model = Encoder().eval()
    c = torch.randn(4, 20)
    x = torch.randn(4, 10, 17, 19)
    live = torch.ones(4, 10, dtype=torch.bool)
    live[0, 1] = False
    a, z, u = model(c, x, live)
    order = [2, 1, 0, 4, 3, 7, 5, 6, 8, 9]
    b, z2, u2 = model(c, x[:, order], live[:, order])
    torch.testing.assert_close(a, b)
    torch.testing.assert_close(u[:, order], u2)
    future = torch.randn(4, 10, 10, 3)
    mask = torch.rand(4, 10, 10) > 0.3
    for single in (True, False):
        l = pathloss(model, z, u, future, mask, single)
        torch.testing.assert_close(l, pathloss(model, z2, u2, future[:, :, order], mask[:, :, order], single))
        assert pathloss(model, z, u, future, mask & False, single) == 0
    print("Hazards, masking and teammate permutations checked")


def main(seeds, route=False):
    prefix = "routepaths" if route else "paths"
    from features14 import development

    dev, truth, m = load_forecasts()
    d, h, r, y = development()
    np.testing.assert_array_equal(y[: len(dev)], truth)
    idx, _, present, code = build(d, h, r)
    live = h[:, -1, :, 5] > 0
    full = live.all(1)
    linked = idx >= 0
    final = np.sign(((live & ~present[:, -1])[:, 5:]).sum(1) - ((live & ~present[:, -1])[:, :5]).sum(1))
    first = np.where(code == 20, 0, 2 * (code % 2) - 1)
    assert (code[~linked] == -1).all()
    np.testing.assert_array_equal(final[linked] + 1, y[linked])
    audit = []
    for group, mask in [("development", np.arange(len(d)) < len(dev)), ("extra", np.arange(len(d)) >= len(dev))]:
        for roster, subset in [("full", full), ("reduced", ~full)]:
            use = mask & subset & linked
            audit.append(
                dict(
                    group=group,
                    roster=roster,
                    linked=use.sum(),
                    first_change=(use & (first != 0)).sum(),
                    transient=(use & (first != 0) & (final == 0)).sum(),
                    reversal=(use & (first * final < 0)).sum(),
                )
            )
    audit = pd.DataFrame(audit)
    print(audit.to_string(index=False))
    b = update(construct(m["candidate"])["both"], np.load(DEST / "refitfine-partial.npy")[:, :, [0, 2]].sum(2))
    original = prefix
    if "--residual" in sys.argv:
        prefix = "res" + prefix
    pred = {}
    swaps = {}
    for mode in MODES:
        source = original if mode in ("base", "hazard", "masked") else prefix
        allp = np.array([np.load(DEST / f"{source}-{seed}-{mode}.npy") for seed in seeds], float)
        assert allp.shape == (len(seeds), 11 if mode in ("base", "combined") else 1, len(dev), 3)
        np.testing.assert_allclose(allp.sum(3), 1, atol=1e-6)
        pred[mode] = allp[:, 0]
        if allp.shape[1] > 1:
            swaps[mode] = allp[:, 1:].mean(0)
    rows = []
    attribution = []
    components = []

    def endpoint(q):
        out = b.copy()
        out[:, :3] = 0.75 * b[:, :3] + 0.25 * b[:, :3].sum(1, keepdims=True) * q
        np.testing.assert_allclose(out.sum(1), 1, atol=1e-6)
        return out

    for group, mask in [("all", np.ones(len(dev), bool)), ("ten", full[: len(dev)])]:
        w = weights(dev[mask])
        series = dev.series.to_numpy()[mask]

        def score(p, mask=mask):
            return ((p[mask] - np.eye(5)[truth[mask]]) ** 2).sum(1)

        ref = score(b)
        losses = {k: score(endpoint(a.mean(0))) for k, a in pred.items()}
        losses["selected"] = ref
        for mode, a in pred.items():
            q = a.mean(0)
            change = q[:, 0] + q[:, 2]
            direction = q[:, 2] / change
            mass = b[:, 0] + b[:, 2]
            old_direction = b[:, 2] / mass
            for part in ("change", "direction", "signed"):
                new = b.copy()
                total = mass if part != "change" else 0.75 * mass + 0.25 * change * b[:, :3].sum(1)
                right = old_direction if part == "change" else 0.75 * old_direction + 0.25 * direction
                if part == "signed":
                    gap = np.clip(endpoint(q)[:, 2] - endpoint(q)[:, 0], -mass, mass)
                    right = 0.5 + 0.5 * gap / mass
                new[:, 0] = total * (1 - right)
                new[:, 2] = total * right
                new[:, 1] = b[:, :3].sum(1) - total
                np.testing.assert_allclose(new.sum(1), 1, atol=1e-6)
                assert new.min() >= -1e-10
                by = pd.Series(w * (ref - score(new))).groupby(series).sum().to_numpy()
                lo, hi = np.quantile(np.random.default_rng(1515).choice(by, (20000, 16)).sum(1), [0.025, 0.975])
                components.append(
                    dict(
                        group=group,
                        recipe=mode,
                        part=part,
                        reference=w @ ref,
                        brier=w @ score(new),
                        gain=by.sum(),
                        lower=lo,
                        upper=hi,
                        improved=(by > 0).sum(),
                    )
                )
        for ctrl, mode in (
            [("selected", k) for k in MODES]
            + [("base", k) for k in MODES[1:]]
            + [("single", "joint"), ("shuffled", "joint")]
        ):
            by = pd.Series(w * (losses[ctrl] - losses[mode])).groupby(series).sum().to_numpy()
            assert len(by) == 16
            lo, hi = np.quantile(np.random.default_rng(1515).choice(by, (20000, 16)).sum(1), [0.025, 0.975])
            wins = sum(
                w @ score(endpoint(a)) < w @ (ref if ctrl == "selected" else score(endpoint(pred[ctrl][i])))
                for i, a in enumerate(pred[mode])
            )
            rows.append(
                dict(
                    group=group,
                    windows=mask.sum(),
                    control=ctrl,
                    recipe=mode,
                    reference=w @ losses[ctrl],
                    brier=w @ losses[mode],
                    gain=by.sum(),
                    lower=lo,
                    upper=hi,
                    improved=(by > 0).sum(),
                    seeds=len(seeds),
                    wins=wins,
                )
            )
        for mode, q in swaps.items():
            intact = endpoint(pred[mode].mean(0))
            active = live[: len(dev)][mask].T
            delta = np.array([score(endpoint(v)) - losses[mode] for v in q])
            impact = np.array([np.abs((endpoint(v) - intact)[mask] @ np.array([-1, 0, 1, 0, 0])) for v in q])
            by = pd.Series(w * (delta * active).sum(0) / active.sum(0)).groupby(series).sum().to_numpy()
            lo, hi = np.quantile(np.random.default_rng(1515).choice(by, (20000, 16)).sum(1), [0.025, 0.975])
            attribution.append(
                dict(
                    group=group,
                    recipe=mode,
                    windows=mask.sum(),
                    active_substitutions=active.sum(),
                    mean_abs_signed_shift=w @ ((impact * active).sum(0) / active.sum(0)),
                    gain=by.sum(),
                    lower=lo,
                    upper=hi,
                    improved=(by > 0).sum(),
                )
            )
    table = pd.DataFrame(rows)
    att = pd.DataFrame(attribution)
    print(table.query("group=='all'").round(6).to_string(index=False))
    print(att.round(6).to_string(index=False))
    if seeds == SEEDS:
        pd.DataFrame(components).to_csv(DEST / f"{prefix}_components.csv", index=False)
        for name, df in [("audit", audit), ("loss", table), ("freeze", att)]:
            df.to_csv(DEST / f"{prefix}_{name}.csv", index=False)


if __name__ == "__main__":
    check()
    if "--test" not in sys.argv:
        main(SEEDS[:1] if "--first" in sys.argv else SEEDS, "--route" in sys.argv)
