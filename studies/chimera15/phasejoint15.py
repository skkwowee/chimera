"""Learn five outcomes with event-relative timing and individual histories."""

import numpy as np
import torch
from phasegru15 import auxiliary, distances
from sequence15 import Change
from swing15 import DEST, load_forecasts, partition, round_weights
from territorywin15 import SEEDS
from torch import nn

MODES = ("ordinary", "clock", "direct", "route", "current", "peer", "reversed", "coarse")


def main():
    from coordinate14 import no_map
    from features14 import development

    d, h, r, y = development()
    dev, truth, _ = load_forecasts()
    np.testing.assert_array_equal(y[: len(dev)], truth)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    obs = np.load(DEST / "clock_local.npy")
    take = np.flatnonzero(h[:, -1, 0, 13] > 0)
    dist = distances(d.iloc[take].reset_index(drop=True), h[take], obs[take])
    c, x, alive = no_map(d, h, r, "cuda")
    w = torch.tensor(round_weights(d), device="cuda", dtype=torch.float32)
    labels = torch.tensor(y, device="cuda", dtype=torch.long)
    frames = torch.arange(17, device="cuda") // 4
    for mode in MODES:
        age = obs[:, 0].copy()
        if mode == "coarse":
            age = 5 * np.floor(age / 5)
        times = np.maximum(age[:, None] - np.arange(0, 41, 5), 0) / 5
        times[take, 0] = 1
        if mode == "ordinary":
            times.fill(0)
        context = torch.cat([c, torch.tensor(times, device="cuda", dtype=x.dtype)], 1)
        more = torch.zeros((*x.shape[:3], 3), device="cuda")
        if mode not in ("ordinary", "coarse", "clock"):
            extra = auxiliary(dist, obs[take], h[take], mode)
            extra[..., 0] = 0
            more[take] = torch.tensor(extra, device="cuda")[:, frames]
        z = torch.cat([x, more], 3)
        pred = np.full((len(SEEDS), 3, len(dev), 5), np.nan, np.float32)
        for fold in range(8):
            tr, te = partition(d, fold)
            train = torch.tensor(tr, device="cuda")
            test = torch.tensor(te.copy(), device="cuda")
            for j, seed in enumerate(SEEDS):
                torch.manual_seed(seed)
                net = Change(z.size(3), context.size(1), 17, True)
                net.out[-1] = nn.Linear(96, 5)
                net = net.cuda()
                opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.03)
                for epoch in range(1, 13):
                    net.train()
                    for b in train[torch.randperm(len(train), device="cuda")].split(384):
                        logits = net(context[b], z[b], alive[b]).reshape(-1, 5)
                        cost = nn.functional.cross_entropy(logits, labels[b], reduction="none")
                        opt.zero_grad(set_to_none=True)
                        (cost * w[b]).mean().backward()
                        nn.utils.clip_grad_norm_(net.parameters(), 1)
                        opt.step()
                    if epoch in (5, 8, 12):
                        net.eval()
                        with torch.no_grad():
                            p = torch.cat(
                                [net(context[b], z[b], alive[b]).reshape(-1, 5).softmax(1) for b in test.split(512)]
                            )
                            pred[j, (5, 8, 12).index(epoch), te] = p.cpu().numpy()
            print(mode, fold, flush=True)
        np.testing.assert_allclose(pred.sum(3), 1, atol=1e-6)
        np.save(DEST / f"phasejoint-{mode}.npy", pred)


if __name__ == "__main__":
    main()
