"""Learn shared scene probabilities and derive advantage changes from player states."""

import numpy as np
import pandas as pd
import torch
from counts15 import outcomes
from sequence15 import Change
from swing15 import DEST, load_forecasts, partition, round_weights, score
from torch import nn
from transitions15 import SEEDS, shuffled, targets

MODES = ("independent", "marginal", "joint", "jointstatus")


class Scene(Change):
    def __init__(self, mode):
        super().__init__(76, 55, 17, True)
        self.mode = mode
        self.out[-1] = nn.Linear(96, 4)
        self.states = nn.Sequential(nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 20))
        with torch.no_grad():
            self.states[-1].bias.view(4, 5)[:, 0] -= 1.5

    def readout(self, c, z, valid):
        mixture = super().readout(c, z, valid).view(-1, 4)
        logits = self.states(z).reshape(-1, 10, 4, 5).transpose(1, 2)
        if self.mode == "independent":
            mixture = mixture[:, :1]
            logits = logits[:, :1]
        prior = mixture.log_softmax(1)
        logp = logits.log_softmax(-1)
        inactive = logp[..., 0].exp() * valid[:, None, :]
        q = (prior.exp().unsqueeze(-1) * outcomes(inactive)).sum(1)
        return q, prior, logp


def loss(outputs, y, states, mode):
    q, prior, logp = outputs
    primary = -q.gather(1, y[:, None]).flatten().clamp_min(1e-8).log()
    if mode == "noaux":
        return primary
    if mode in ("jointstatus", "marginalstatus"):
        logp = torch.stack((logp[..., 0], logp[..., 1:].logsumexp(-1)), -1)
        states = states.clamp_max(1)
    known = states >= 0
    selected = logp.gather(-1, states.clamp_min(0)[:, None, :, None].expand(-1, prior.size(1), -1, 1)).squeeze(-1)
    if mode in ("marginal", "marginalstatus", "shuffle"):
        aux = ((prior[:, :, None] + selected).logsumexp(1) * known).sum(-1)
    else:
        aux = (prior + (selected * known[:, None, :]).sum(-1)).logsumexp(1)
    return primary - 0.5 * aux * known.any(1) / known.sum(1).clamp_min(1)


def check():
    torch.manual_seed(15)
    x = torch.randn(5, 17, 10, 76)
    c = torch.randn(5, 55)
    v = torch.rand(5, 10) > 0.3
    v[:, 0] = True
    t = torch.randint(0, 5, (5, 10)).masked_fill(~v, -1)
    t[0] = -1
    y = torch.arange(5) % 3
    order = [2, 3, 4, 0, 1, 8, 9, 5, 6, 7]
    for mode in MODES:
        model = Scene(mode).eval()
        out = model(c, x, v)
        a = loss(out, y, t, mode)
        b = loss(model(c, x[:, :, order], v[:, order]), y, t[:, order], mode)
        torch.testing.assert_close(a, b)
        torch.testing.assert_close(out[0].sum(1), torch.ones(5))
        torch.testing.assert_close(a[0], -out[0][0, 0].log())
        a.mean().backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters())
    print("Scene checks passed", flush=True)


def main(
    prefix="scene",
    modes=MODES,
    seeds=SEEDS,
    extra=None,
    save_players=False,
    map_transform=None,
    exclude_maps=True,
    after_fit=None,
    factory=Scene,
    metrics_name=None,
    training_views=None,
):
    from coordinate14 import no_map
    from features14 import development

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    d, h, r, y = development()
    dev, labels, _ = load_forecasts()
    pd.testing.assert_frame_equal(dev, d.iloc[: len(dev)][dev.columns], check_dtype=False)
    np.testing.assert_array_equal(labels, y[: len(dev)])
    a, idx = targets(d, h, r)
    original = no_map(d, h, r, "cuda")
    if map_transform is None or not exclude_maps:
        splits = [(i, None, *partition(d, i)) for i in range(8)]
    else:
        from transfer15 import partitions

        splits = list(partitions(d, y))
    np.testing.assert_array_equal(np.sort(np.concatenate([test for _, _, _, test in splits])), np.arange(len(dev)))
    w = torch.tensor(round_weights(d), device="cuda", dtype=torch.float32)
    t = torch.tensor(y, device="cuda", dtype=torch.long)

    valid = labels < 3
    rows = []
    for mode in modes:
        inputs = original if map_transform is None else map_transform(original, mode)
        objective = mode if extra is None and map_transform is None else "marginal"
        states = torch.tensor((shuffled(a) if mode == "shuffle" else a)[:, :, 1], device="cuda")
        xs, ys, labels5, pick = inputs, t, states, None
        if training_views is not None:
            xs, ys, labels5, pick = training_views(d, h, r, idx, inputs, t, states, mode)
        additional = None if extra is None else extra(xs, h, r, mode)
        pred = np.full((len(seeds), len(dev), 3), np.nan)
        if save_players:
            people = np.full((len(seeds), len(dev), 10, 5), np.nan, dtype=np.float32)
        for fold, held_map, train, test in splits:
            linked = idx[train]
            linked = linked[linked >= 0]
            assert np.isin(linked, partition(d, fold)[0]).all()
            if held_map is not None:
                assert not d.iloc[linked]["map"].eq(held_map).any()
            tr = torch.tensor(train[y[train] < 3], device="cuda")
            te = torch.tensor(test, device="cuda")
            for i, seed in enumerate(seeds):
                torch.manual_seed(seed)
                model = factory(mode).cuda()
                opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.03)
                for epoch in range(12):
                    model.training_epoch = epoch
                    for batch in tr[torch.randperm(len(tr), device="cuda")].split(384):
                        row = batch if pick is None else pick(batch, epoch)
                        outputs = model(*(a[row] for a in xs))
                        cost = loss(outputs, ys[row], labels5[row], objective)
                        if additional is not None:
                            cost = additional(model, row, cost, ys, labels5, outputs)
                        cost = (cost * w[batch]).mean()
                        opt.zero_grad(set_to_none=True)
                        cost.backward()
                        nn.utils.clip_grad_norm_(model.parameters(), 1)
                        opt.step()
                model.eval()
                with torch.no_grad():
                    batches = [model(*(a[b] for a in inputs)) for b in te.split(512)]
                    pred[i, test] = torch.cat([out[0] for out in batches]).cpu().numpy()
                    if save_players:
                        people[i, test] = (
                            torch.cat(
                                [(prior[:, :, None, None] + logp).logsumexp(1).exp() for _, prior, logp in batches]
                            )
                            .cpu()
                            .numpy()
                        )
                if after_fit is not None:
                    after_fit(model, inputs, d, y, train, test, i)
            print(mode, fold, held_map, flush=True)
        np.testing.assert_allclose(pred.sum(-1), 1, atol=1e-5)
        assert (pred >= 0).all()
        np.save(DEST / f"{prefix}-{mode}.npy", pred)
        if save_players:
            np.testing.assert_allclose(people.sum(-1), 1, atol=1e-6)
            np.save(DEST / f"{prefix}-players-{mode}.npy", people.mean(0))
        q = pred.mean(0)[valid]
        rows.append(dict(recipe=mode, **score(dev[valid], (labels[valid] != 1).astype(int), q[:, 0] + q[:, 2])))
        pd.DataFrame(rows).to_csv(DEST / f"{metrics_name or prefix}.csv", index=False)


if __name__ == "__main__":
    check()
    main()
