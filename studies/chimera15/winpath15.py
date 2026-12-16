"""Predict the round result jointly with later observed objective activation."""

import numpy as np
import torch
from sequence15 import Change
from swing15 import DEST, load_forecasts, partition, round_weights
from territorywin15 import SEEDS
from torch import nn

MODES = ("zero", "route", "light", "shuffled", "independent", "early")


def targets(d, h):
    active = h[:, -1, 0, 13] > 0
    keys = [d.series, d.demo, d["round"]]
    future = d.assign(on=active).groupby(["series", "demo", "round"]).on.transform("max").to_numpy()
    assert not (active & ~future).any()
    assert d.groupby(keys).win.nunique().max() == 1
    return active, future


def cost(logits, y, aux, known, mode):
    joint = logits.reshape(-1, 2, 2).log_softmax(2)
    marginal = logits.reshape(-1, 2, 2).logsumexp(2)
    main = nn.functional.cross_entropy(marginal, y, reduction="none")
    if mode == "zero":
        return main
    if mode == "shuffled":
        aux = aux.clone()
        for side in [0, 1]:
            mask = known & (y == side)
            aux[mask] = aux[mask].roll(1)
    cond = joint[torch.arange(len(y), device=y.device), y, aux]
    if mode == "independent":
        cond = -nn.functional.cross_entropy(logits.reshape(-1, 2, 2).logsumexp(1), aux, reduction="none")
    return main - (0.15 if mode == "light" else 0.5) * known * cond


def main():
    from coordinate14 import no_map
    from features14 import development

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    d, h, r, _ = development()
    dev, _, _ = load_forecasts()
    c, x, alive = no_map(d, h, r, "cuda")
    active, future = targets(d, h)
    # Use exact seconds, even if a five-second window is missing.
    next_seen = d.seconds.where(active).groupby([d.series, d.demo, d["round"]]).bfill()
    soon = ((next_seen - d.seconds) <= 10).to_numpy()
    y = torch.tensor(d.win.to_numpy(copy=True), device="cuda", dtype=torch.long)
    known = torch.tensor(~active, device="cuda")
    w = torch.tensor(round_weights(d), device="cuda", dtype=torch.float32)
    for mode in MODES:
        label = torch.tensor(soon if mode == "early" else future, device="cuda", dtype=torch.long)
        pred = np.full((len(SEEDS), 3, len(dev)), np.nan)
        for fold in range(8):
            tr, te = partition(d, fold)
            train = torch.tensor(tr, device="cuda")
            test = torch.tensor(te.copy(), device="cuda")
            for j, seed in enumerate(SEEDS):
                torch.manual_seed(seed)
                model = Change(76, 55, 17, True)
                model.out[-1] = nn.Linear(96, 4)
                model = model.cuda()
                opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.03)
                for epoch in range(1, 13):
                    model.train()
                    for b in train[torch.randperm(len(train), device="cuda")].split(384):
                        logit = model(c[b], x[b], alive[b]).reshape(-1, 4)
                        loss = (cost(logit, y[b], label[b], known[b], mode) * w[b]).mean()
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        nn.utils.clip_grad_norm_(model.parameters(), 1)
                        opt.step()
                    if epoch in (5, 8, 12):
                        model.eval()
                        with torch.no_grad():
                            p = torch.cat(
                                [
                                    model(c[b], x[b], alive[b]).reshape(-1, 4).softmax(1)[:, 2:].sum(1)
                                    for b in test.split(512)
                                ]
                            )
                            pred[j, (5, 8, 12).index(epoch), te] = p.cpu().numpy()
            print(mode, fold, flush=True)
        assert np.isfinite(pred).all()
        np.save(DEST / f"winpath-{mode}.npy", pred)


if __name__ == "__main__":
    main()
