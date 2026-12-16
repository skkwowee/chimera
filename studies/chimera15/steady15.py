"""Regularize winner probability revisions on linked replay windows during training."""

import sys

import numpy as np
import torch
from earlywin15 import SEEDS
from normalize15 import prepare
from revision15 import windows
from sequence15 import Change
from swing15 import DEST, load_forecasts, partition, round_weights
from torch.nn import functional as F

MODES = ("stable", "quiet", "repeat", "plain", "every")


def objective(scores, t, w, mask, mode):
    now, old = scores.chunk(2)
    point = F.binary_cross_entropy_with_logits(now, t, reduction="none")
    extra = (now.sigmoid() - old.sigmoid()).square() * mask
    return ((point + (0 if mode == "plain" else 4) * extra) * w).mean()


def main(
    transfer,
    test,
    view=None,
    modes=MODES,
    study=None,
    seeds=SEEDS,
    after_fit=None,
    factory=None,
    auxiliary=None,
    uniform_modes=(),
):
    from coordinate14 import no_map
    from features14 import development

    d, h, r, _ = development()
    dev, _, _ = load_forecasts()
    prev, groups = windows(d, h)
    n = len(dev)
    prior = np.where(prev < 0, np.arange(len(d)), prev)
    masks = dict(
        stable=groups["stable"],
        quiet=groups["quiet"],
        repeat=groups["stable"],
        plain=groups["stable"],
        every=groups["linked"],
    )
    splits = []
    for f in range(8):
        train, evaluation = partition(d, f)
        for name in [None] if not transfer else sorted(d.iloc[evaluation]["map"].unique()):
            same = d["map"].eq(name).to_numpy()
            tr = train[~same[train]]
            te = evaluation[same[evaluation]] if name else evaluation
            assert np.isin(prior[tr], tr).all()
            splits.append((f, name, tr, te))
    np.testing.assert_array_equal(np.sort(np.concatenate([te for _, _, _, te in splits])), np.arange(n))
    if test:
        s = torch.tensor([1.0, -1.0, 1.0, 1.0], requires_grad=True)
        y = torch.ones(2)
        for mode in modes:
            cost = objective(s, y, y, y, mode)
            base = F.binary_cross_entropy_with_logits(s[:2], y)
            penalty = 2 * (s[1].sigmoid() - s[3].sigmoid()).square()
            torch.testing.assert_close(cost, base if mode == "plain" else base + penalty)
            cost.backward()
            assert torch.isfinite(s.grad).all()
        print("Checked loss, links and partitions", len(splits))
        return
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    original = no_map(d, h, r, "cuda")
    original[0][:, [16, 17, 38]] = 0
    y = torch.tensor(d.win.to_numpy(copy=True), device="cuda", dtype=torch.float32)
    w = torch.tensor(round_weights(d), device="cuda", dtype=torch.float32)
    link = torch.tensor(prior, device="cuda")
    prefix = (study or ("steady" if view is None else "steadyspace")) + ("maps" if transfer else "")
    for mode in modes:
        weight = torch.ones_like(w) if mode in uniform_modes else w
        inputs = original if view is None else view(original, mode)
        mask = torch.tensor(masks[mode if view is None else "stable"], device="cuda")
        pred = np.full((len(seeds), n), np.nan)
        for f, name, tr, te in splits:
            c, x, alive = prepare(inputs, tr, "all")
            train = torch.tensor(tr.copy(), device="cuda")
            evaluation = torch.tensor(te.copy(), device="cuda")
            for j, seed in enumerate(seeds):
                torch.manual_seed(seed)
                model = (Change(76, 55, 17, True) if factory is None else factory(mode)).cuda()
                opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.03)
                for _epoch in range(6 if view is None else 2):
                    for b in train[torch.randperm(len(train), device="cuda")].split(256):
                        ix = torch.cat([b, b if mode == "repeat" else link[b]])
                        scores = model(c[ix], x[ix], alive[ix])
                        loss = objective(scores, y[b], weight[b], mask[b], mode)
                        if auxiliary is not None:
                            loss = loss + auxiliary(model, b, weight[b], mode)
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
                        opt.step()
                model.eval()
                with torch.no_grad():
                    pred[j, te] = (
                        torch.cat([model(c[b], x[b], alive[b]).sigmoid() for b in evaluation.split(512)]).cpu().numpy()
                    )
                if after_fit is not None:
                    after_fit(model, c, x, alive, evaluation, j)
            print(mode, f, name, flush=True)
        assert np.isfinite(pred).all()
        np.save(DEST / f"{prefix}-{mode}.npy", pred)


if __name__ == "__main__":
    main("--maps" in sys.argv, "--test" in sys.argv)
