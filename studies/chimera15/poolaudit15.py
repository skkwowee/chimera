"""Hold the fitted winner model fixed and perturb just the separation readout."""

import sys

import numpy as np
import pandas as pd
import torch
from firstweight15 import interval
from revision15 import windows
from steadyassign15 import FRESH
from swing15 import DEST, load_forecasts, weights
from widejoint15 import train
from widepool15 import Pool


class Audit(Pool):
    def readout(self, c, z, valid):
        if not self.training:
            self.players = z
        return super().readout(c, z, valid)


def variants(model, logits, valid):
    z = model.players.reshape(-1, 2, 5, 64)
    delta = z - z.mean(2, keepdim=True)
    p = model.logp.exp()[..., :5]

    def correction(prob):
        x = torch.einsum("bhtp,btpd->bhtd", prob, delta).flatten(1)
        return (model.adjust(x) - model.adjust(torch.zeros_like(x))).flatten() * valid.bool().all(1)

    base = logits - correction(p)
    variants = [base, base + correction(p.flip(1))]
    for i in range(5):
        for j in range(5):
            shifted = torch.stack([p[:, :, 0].roll(i, 2), p[:, :, 1].roll(j, 2)], 2)
            variants.append(base + correction(shifted))
    result = torch.stack(variants, 1).sigmoid()
    torch.testing.assert_close(result[:, 2], logits.sigmoid())
    reduced = ~valid.bool().all(1)
    torch.testing.assert_close(result[reduced], result[reduced, :1].expand(-1, 27))
    return result


def run(transfer, test):
    dev, _, _ = load_forecasts()
    out = np.full((len(FRESH), len(dev), 27), np.nan)

    @torch.no_grad()
    def audit(model, c, x, alive, te, j):
        for b in te.split(512):
            y = model(c[b], x[b], alive[b])
            out[j, b.cpu().numpy()] = variants(model, y, alive[b]).cpu().numpy()

    if test:
        from partnernav15 import augment

        model = Audit("moving").eval()
        v = torch.ones(7, 10, dtype=torch.bool)
        v[2, 0] = False
        x = augment((torch.randn(7, 55), torch.randn(7, 17, 10, 76), v), "moving", torch.rand(7, 3, 10, 10))
        assert variants(model, model(*x), v).shape == (7, 27)
    train(transfer, test, ("moving",), Audit, "poolaudit", audit)
    if test:
        return
    suffix = "maps" if transfer else ""
    assert np.isfinite(out).all()
    np.testing.assert_allclose(out[:, :, 2], np.load(DEST / f"widepool{suffix}-moving.npy"), atol=1e-5)
    np.save(DEST / f"poolaudit{suffix}-local.npy", out)


def compare():
    from features14 import development

    dev, _, _ = load_forecasts()
    _, h, _, _ = development()
    q = windows(dev, h)[1]["quiet"]
    first = dev[q].sort_values("seconds").drop_duplicates(["series", "demo", "round"])
    rows = []
    for suffix in ("", "maps"):
        pred = np.load(DEST / f"poolaudit{suffix}-local.npy").mean(0)
        for sample, frame in dict(first=first, window=dev[q]).items():
            ix = dev.index.get_indexer(frame.index)
            w = weights(frame) if sample == "first" else np.full(len(ix), 1 / len(ix))
            p = pred[ix]
            error = (p - frame.win.to_numpy()[:, None]) ** 2
            new = error[:, 2]
            for name, cols in dict(
                disabled=[0],
                time=[1],
                first_side=[7, 12, 17, 22],
                second_side=[3, 4, 5, 6],
                both=[2 + 5 * i + j for i in range(1, 5) for j in range(1, 5)],
            ).items():
                old = error[:, cols].mean(1)
                rows.append(
                    dict(
                        split=suffix or "teams",
                        sample=sample,
                        windows=len(ix),
                        control=name,
                        assignments=len(cols),
                        mean_absolute_change=w @ abs(p[:, cols] - p[:, 2:3]).mean(1),
                        reference=w @ old,
                        brier=w @ new,
                        **interval(frame, w, old - new),
                    )
                )
    table = pd.DataFrame(rows)
    table.to_csv(DEST / "poolaudit.csv", index=False)
    print(table.round(7).to_string(index=False))


if __name__ == "__main__":
    if "--compare" in sys.argv:
        compare()
    else:
        run("--maps" in sys.argv, "--test" in sys.argv)
