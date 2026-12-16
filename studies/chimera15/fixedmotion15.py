"""Test fixed winner networks under cyclic permutations of active teammate histories."""

import sys

import numpy as np
import pandas as pd
import torch
from checksubstitute15 import interval
from revision15 import windows
from steady15 import main
from steadyassign15 import FRESH, view
from swing15 import DEST, load_forecasts, weights

SETS = {
    "all": [*range(15, 19), *range(35, 76)],
    "speed": list(range(15, 19)),
    "social": list(range(35, 54)),
    "activity": list(range(54, 76)),
}
MODES = ("all", "t", "ct", "speed", "social", "activity")


def rotate(x, active, mode, offset):
    use = SETS.get(mode, SETS["all"])
    z = x.clone()
    v = x[:, 0, :, use].reshape(-1, 5, len(use))
    mask = active.reshape(-1, 5).bool()
    order = torch.argsort((~mask).long(), dim=1, stable=True)
    idx = order.gather(1, (mask.long().cumsum(1) - 1 + offset) % mask.sum(1, keepdim=True).clamp_min(1))
    if mode in ("t", "ct"):
        mask = mask.clone()
        mask[int(mode == "t") :: 2] = False
    moved = torch.where(mask[:, :, None], v.gather(1, idx[:, :, None].expand_as(v)), v)
    z[:, 0, :, use] = moved.reshape(-1, 10, len(use))
    return z


def check():
    torch.manual_seed(15)
    x = torch.randn(80, 1, 10, 76)
    a = torch.rand(80, 10) > 0.3
    a[:2] = False
    a[2] = True
    c = torch.randn(80, 55)
    torch.testing.assert_close(rotate(x, a, "all", 1), view((c, x, a), "peer")[1])
    for mode in MODES:
        for offset in range(1, 5):
            z = rotate(x, a, mode, offset)
            torch.testing.assert_close(z[:, 0][~a], x[:, 0][~a])
            torch.testing.assert_close(z.reshape(-1, 5, 76).sum(1), x.reshape(-1, 5, 76).sum(1))
            torch.testing.assert_close(z[:, :, :, :15], x[:, :, :, :15])
            if mode == "t":
                torch.testing.assert_close(z[:, :, 5:], x[:, :, 5:])
            if mode == "ct":
                torch.testing.assert_close(z[:, :, :5], x[:, :, :5])
            torch.testing.assert_close(rotate(z, a, mode, -offset), x)
    print("Rotation checks passed")


def run(transfer, test):
    d, _, _ = load_forecasts()
    prefix = "fixedmotion" + ("maps" if transfer else "")
    out = np.full((len(FRESH), len(MODES), 4, len(d)), np.nan, np.float32)

    @torch.no_grad()
    def after(model, c, x, active, te, j):
        for b in te.split(512):
            for k, mode in enumerate(MODES):
                for shift in range(1, 5):
                    z = rotate(x[b], active[b], mode, shift)
                    out[j, k, shift - 1, b.cpu().numpy()] = model(c[b], z, active[b]).sigmoid().cpu().numpy()

    main(transfer, test, view, ("moving",), study="fixedmotion", seeds=FRESH, after_fit=after)
    if test:
        return
    assert np.isfinite(out).all()
    np.save(DEST / f"{prefix}-swaps.npy", out)
    score(transfer)


def score(transfer):
    from features14 import development

    d, _, _ = load_forecasts()
    _, h, _, _ = development()
    _, groups = windows(d, h)
    suffix = "maps" if transfer else ""
    prefix = "fixedmotion" + suffix
    ref = np.load(DEST / f"steadyassign{suffix}-moving.npy")
    pred = np.load(DEST / f"{prefix}-moving.npy")
    print("reproduction max error", np.abs(ref - pred).max(), flush=True)
    np.testing.assert_allclose(pred, ref, atol=1e-5)
    alt = np.load(DEST / f"{prefix}-swaps.npy")
    y = d.win.to_numpy()
    p = pred.mean(0)
    rows = []
    for group, mask in [
        ("all", np.ones(len(d), bool)),
        ("ten", groups["ten"]),
        ("quiet", groups["quiet"]),
        ("changed", groups["changed"]),
    ]:
        frame = d[mask]
        w = weights(frame)
        base = (p[mask] - y[mask]) ** 2
        for k, mode in enumerate(MODES):
            q = alt[:, k].astype(float).mean(0)[:, mask]
            change = np.abs(q - p[mask])
            for rule, v in [("average_loss", q), ("average_prediction", q.mean(0, keepdims=True))]:
                loss = ((v - y[mask]) ** 2).mean(0)
                rows.append(
                    dict(
                        group=group,
                        mode=mode,
                        rule=rule,
                        windows=mask.sum(),
                        correct=w @ base,
                        altered=w @ loss,
                        absolute=w @ change.mean(0),
                        **interval(frame, w, loss - base),
                    )
                )
    table = pd.DataFrame(rows)
    print(table[(table.rule == "average_loss") & table.group.isin(["all", "quiet"])].round(7).to_string(index=False))
    table.to_csv(DEST / f"{prefix}.csv", index=False)


if __name__ == "__main__":
    check()
    transfer = "--maps" in sys.argv
    if "--score" in sys.argv:
        score(transfer)
    else:
        run(transfer, "--test" in sys.argv)
