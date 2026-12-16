"""Train a winner model with comparisons across same-clock rounds from the same half."""

import sys

import numpy as np
import torch
from earlywin15 import SEEDS
from normalize15 import prepare
from sequence15 import Change
from swing15 import DEST, load_forecasts, partition, round_weights
from torch.nn import functional as F

MODES = ("paired", "unpaired", "snapshot", "scrambled")
EPOCHS = 6


def partners(d, h):
    full = (h[:, -1, :, 5] > 0).all(1)
    half = (d["round"] - 1) // 12
    active = h[:, -1, 0, 13] > 0
    ix = np.arange(len(d))
    result = np.tile(ix, (EPOCHS, 1))
    groups = d.groupby(["series", "demo", half, d.seconds, active, full]).indices
    for indices in groups.values():
        if not full[indices[0]] or half.iloc[indices[0]] >= 2 or len(indices) < 2:
            continue
        seq = indices[np.argsort(d["round"].to_numpy()[indices])]
        for j in range(EPOCHS):
            result[j, seq] = np.roll(seq, 1 + j % (len(seq) - 1))
    for row in result:
        assert np.array_equal(np.sort(row), ix)
        assert np.array_equal(d.seconds.to_numpy()[row], d.seconds.to_numpy())
        assert np.array_equal(half.to_numpy()[row], half.to_numpy())
        assert np.array_equal(d.series.to_numpy()[row], d.series.to_numpy())
        assert np.array_equal(d.demo.to_numpy()[row], d.demo.to_numpy())
        assert full[row[row != ix]].all()
    return result


def objective(scores, y, w, valid, mode):
    # All arms use the same examples, loss scale for the pointwise term and optimizer steps.
    a, b = scores.chunk(2)
    u, v = y.chunk(2)
    base = F.binary_cross_entropy_with_logits(scores, y, reduction="none") * w
    if mode == "unpaired":
        return base.mean()
    target = (1 + u - v) / 2
    if mode == "scrambled":
        target = target.clone()
        target[valid] = target[valid].roll(1)
    cost = F.binary_cross_entropy_with_logits(a - b, target, reduction="none")
    return base.mean() + 0.5 * (cost * valid * w.chunk(2)[0]).mean()


def main(transfer, test, cross=None):
    from coordinate14 import no_map
    from features14 import development

    d, h, r, _ = development()
    dev, _, _ = load_forecasts()
    pairs = partners(d, h)
    n = len(dev)
    splits = []
    for f in range(8):
        train, evaluation = partition(d, f)
        for name in [None] if not transfer else sorted(d.iloc[evaluation]["map"].unique()):
            same = d["map"].eq(name).to_numpy()
            tr = train[~same[train]]
            te = evaluation[same[evaluation]] if name else evaluation
            assert np.isin(pairs[:, tr], tr).all()
            splits.append((f, name, tr, te, pairs if cross is None else cross(d, h, tr)))
    np.testing.assert_array_equal(np.sort(np.concatenate([te for _, _, _, te, _ in splits])), np.arange(n))
    print(
        len(splits),
        "splits",
        sum(np.sum(partner[0, tr] != tr) for _, _, tr, _, partner in splits),
        "training pairs counted by focal row across splits",
        flush=True,
    )
    if test:
        for mode in MODES:
            s = torch.randn(12, requires_grad=True)
            y = torch.arange(12).float() % 2
            loss = objective(s, y, torch.ones(12), torch.ones(6, dtype=torch.bool), mode)
            loss.backward()
            assert torch.isfinite(s.grad).all()
        return
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    original = no_map(d, h, r, "cuda")
    y = torch.tensor(d.win.to_numpy(copy=True), device="cuda", dtype=torch.float32)
    w = torch.tensor(round_weights(d), device="cuda", dtype=torch.float32)
    if cross is not None:
        original[0][:, [16, 17, 38]] = 0
    prefix = ("roundcontrast" if cross is None else "crossround") + ("maps" if transfer else "")
    for mode in MODES:
        pred = np.full((len(SEEDS), n), np.nan)
        for f, name, tr, te, partner in splits:
            pair = torch.tensor(partner, device="cuda")
            c, x, alive = prepare(original, tr, "all")
            train = torch.tensor(tr.copy(), device="cuda")
            evaluation = torch.tensor(te.copy(), device="cuda")
            for j, seed in enumerate(SEEDS):
                torch.manual_seed(seed)
                model = Change(76, 55, 1 if mode == "snapshot" else 17, True).cuda()
                opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.03)
                for epoch in range(EPOCHS):
                    for b in train[torch.randperm(len(train), device="cuda")].split(256):
                        other = pair[epoch, b]
                        ix = torch.cat([b, other])
                        scores = model(c[ix], x[ix], alive[ix])
                        loss = objective(scores, y[ix], w[ix], b != other, mode)
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
                        opt.step()
                model.eval()
                with torch.no_grad():
                    pred[j, te] = (
                        torch.cat([model(c[b], x[b], alive[b]).sigmoid() for b in evaluation.split(512)]).cpu().numpy()
                    )
            print(mode, f, name, flush=True)
        assert np.isfinite(pred).all()
        np.save(DEST / f"{prefix}-{mode}.npy", pred)


if __name__ == "__main__":
    main("--maps" in sys.argv, "--test" in sys.argv)
