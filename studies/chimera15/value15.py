"""Train round value with frozen previous-epoch estimates from later training states."""

import numpy as np
import pandas as pd
import torch
from earlywin15 import SEEDS
from normalize15 import prepare
from sequence15 import Change
from sides15 import metrics
from swing15 import DEST, load_forecasts, partition, round_weights
from torch.nn import functional as F
from transitions15 import targets

MODES = {"observed": (0, 0.0), "self": (0, 0.5), "next": (1, 0.5), "strong": (1, 0.8), "later": (2, 0.5)}
STEPS = (3, 5, 8)


def follow(idx, tr, steps):
    dest = tr.copy()
    for _ in range(steps):
        dest = np.where(dest >= 0, idx[dest.clip(min=0)], -1)
    assert np.isin(dest[dest >= 0], tr).all()
    return dest


def train(inputs, t, w, tr, te, dest, share, seed):
    torch.manual_seed(seed)
    model = Change(76, 55, 17, True).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.03)
    available = dest >= 0
    future = torch.tensor(dest[available], device="cuda")
    linked = torch.tensor(tr[available], device="cuda")
    train_idx = torch.tensor(tr, device="cuda")
    test_idx = torch.tensor(te, device="cuda")

    def logits(idx):
        return model(*(a[idx] for a in inputs))

    @torch.no_grad()
    def predict(index):
        model.eval()
        return torch.cat([logits(b).sigmoid() for b in index.split(512)])

    pred = []
    for epoch in range(1, max(STEPS) + 1):
        target = t.clone()
        if epoch > 1 and share:
            target[linked] = (1 - share) * t[linked] + share * predict(future)
        model.train()
        for batch in train_idx[torch.randperm(len(tr), device="cuda")].split(384):
            cost = F.binary_cross_entropy_with_logits(logits(batch), target[batch], weight=w[batch])
            opt.zero_grad(set_to_none=True)
            cost.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
            opt.step()
        if epoch in STEPS:
            pred.append(predict(test_idx).cpu().numpy())
    return np.stack(pred)


def main():
    from coordinate14 import no_map
    from features14 import development

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    d, h, r, y = development()
    dev, labels, m = load_forecasts()
    pd.testing.assert_frame_equal(dev, d.iloc[: len(dev)][dev.columns], check_dtype=False)
    np.testing.assert_array_equal(y[: len(dev)], labels)
    _, idx = targets(d, h, r)
    x = no_map(d, h, r, "cuda")
    t = torch.tensor(d.win.to_numpy(), device="cuda", dtype=torch.float32)
    base = m["candidate"]["win"][:, 1].astype(float)
    rows = []
    for name, (steps, share) in MODES.items():
        pred = np.full((len(SEEDS), len(STEPS), len(dev)), np.nan)
        for fold in range(8):
            tr, te = partition(d, fold)
            dest = follow(idx, tr, steps)
            if name == "self":
                dest[idx[tr] < 0] = -1
            use = dest >= 0
            np.testing.assert_array_equal(d.win.to_numpy()[tr[use]], d.win.to_numpy()[dest[use]])
            inputs = prepare(x, tr, "all")
            w = torch.zeros(len(d), device="cuda")
            wt = round_weights(d.iloc[tr])
            w[torch.tensor(tr, device="cuda")] = torch.tensor(wt / wt.mean(), device="cuda", dtype=torch.float32)
            for i, seed in enumerate(SEEDS):
                pred[i][:, te] = train(inputs, t, w, tr, te, dest, share, seed)
            print(name, fold, flush=True)
        assert np.all((pred >= 0) & (pred <= 1))
        np.save(DEST / f"value-{name}.npy", pred)
        for epoch, p in zip(STEPS, pred.mean(0), strict=True):
            for mix in (0.25, 1):
                rows.append(
                    dict(
                        recipe=name,
                        epoch=epoch,
                        share=mix,
                        **metrics(dev, dev.win.to_numpy(), (1 - mix) * base + mix * p),
                    )
                )
        pd.DataFrame(rows).to_csv(DEST / "value.csv", index=False)


if __name__ == "__main__":
    main()
