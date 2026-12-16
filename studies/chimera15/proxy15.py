"""Train direction from observed count changes plus partial outcomes on stable windows."""

import numpy as np
import pandas as pd
import torch
from difference15 import Difference
from normalize15 import prepare
from rate15 import SEEDS
from reproduce15 import cached
from swing15 import DEST, load_forecasts, partition, round_weights
from torch.nn import functional as F
from transitions15 import targets

MODES = ("off", "shuffle", "neutral", "sign", "soft", "opening", "early")


def build(d, h, r, y):
    _, idx = targets(d, h, r)
    i = np.flatnonzero(idx >= 0)
    a = h[i, -1, :, 5]
    b = h[idx[i], -1, :, 5]
    assert (a >= b).all() and (b >= 0).all()
    lost = (a - b).reshape(-1, 2, 5).sum(2)
    delta = np.zeros(len(d), np.float32)
    delta[i] = lost[:, 1] - lost[:, 0]
    full = (h[:, -1, :, 5] > 0).all(1)
    eligible = (delta != 0) & (y == 1)
    assert not (eligible & (idx < 0)).any()
    return idx, delta, full, eligible


def labels(delta, mode):
    if mode == "neutral":
        return np.full(len(delta), 0.5)
    if mode == "soft":
        return 0.5 + 0.5 * np.clip(delta / 100, -1, 1)
    return (delta > 0).astype(float)


def fit(inputs, y, w, tr, te, aux, extra, seed, mode, factory=Difference, shares=None, contrast=None):
    torch.manual_seed(seed)
    model = factory(76, 55, 17, True, mode="teams").cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.03)
    generator = torch.Generator(device="cuda").manual_seed(seed + 500)
    contrast_rng = torch.Generator(device="cuda").manual_seed(seed + 1500)

    def forward(b):
        return model(*(a[b] for a in inputs))

    for epoch in range(8):
        order = tr[torch.randperm(len(tr), device="cuda")]
        for step, b in enumerate(order.split(384)):
            cost = F.binary_cross_entropy_with_logits(forward(b), y[b], weight=w[b])
            if shares is not None and hasattr(model, "primary_penalty"):
                cost = cost + model.primary_penalty(shares[b], mode)
            if mode != "off" and (mode != "early" or epoch < 4):
                sample = aux[torch.randint(len(aux), (len(b),), generator=generator, device="cuda")]
                # Preserve dropout and training row permutations for the main task.
                with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                    torch.cuda.manual_seed(seed * 100000 + epoch * 1000 + step)
                    other = forward(sample)
                cost = cost + 0.25 * F.binary_cross_entropy_with_logits(other, extra[sample])
                if shares is not None:
                    cost = cost + model.penalty(shares[sample], mode)
            if contrast is not None:
                with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                    torch.cuda.manual_seed(seed * 100000 + epoch * 1000 + step + 50000)
                    cost = cost + contrast(forward, mode, contrast_rng, len(b))
            opt.zero_grad(set_to_none=True)
            cost.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
            opt.step()
    model.eval()
    with torch.no_grad():
        return torch.cat([forward(b).sigmoid() for b in te.split(512)]).cpu().numpy()


def main(
    prefix="proxy", seeds=SEEDS, modes=MODES, transform=None, player_task=None, trajectories=None, contrast_builder=None
):
    from coordinate14 import no_map
    from features14 import development
    from search14 import target

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    d, h, r, y = development()
    dev, truth, _ = load_forecasts()
    np.testing.assert_array_equal(y[: len(dev)], truth)
    idx, delta, full, eligible = build(d, h, r, y)
    alternatives = {} if trajectories is None else trajectories(h, idx, eligible, full, delta)
    factory, shares = Difference, None
    if player_task is not None:
        factory, make_labels = player_task
        shares = torch.tensor(make_labels(h, idx, full, eligible), device="cuda")
    inputs = no_map(d, h, r, "cuda")
    primary = target(d, y, "direction")
    t = torch.tensor(primary, device="cuda", dtype=torch.float32)
    folds = []
    stats = []
    for fold in range(8):
        train, test = partition(d, fold)
        tr = train[primary[train] >= 0]
        aux = train[eligible[train]]
        if hasattr(factory, "primary_penalty"):
            assert np.isin(idx[tr][idx[tr] >= 0], train).all()
        assert len(aux) > 0 and np.isin(idx[aux], train).all() and not np.intersect1d(tr, aux).size
        scaled = prepare(inputs, tr, "all")
        wt = round_weights(d.iloc[tr])
        w = torch.zeros_like(t)
        w[torch.tensor(tr, device="cuda")] = torch.tensor(wt / wt.mean(), device="cuda", dtype=torch.float32)
        folds.append((scaled, w, torch.tensor(tr, device="cuda"), torch.tensor(test, device="cuda"), aux))
        stats.append(
            dict(
                fold=fold, primary=len(tr), full_primary=full[tr].sum(), partial=len(aux), full_partial=full[aux].sum()
            )
        )
    print(pd.DataFrame(stats).to_string(index=False), flush=True)
    pd.DataFrame(stats).to_csv(DEST / f"{prefix}_coverage.csv", index=False)
    reference = cached()[1]
    assert len(seeds) == len(reference)
    for mode in modes:
        pred = np.full_like(reference, np.nan)
        view = inputs[1] if transform is None else transform(inputs, mode)
        for fold, (scaled, w, tr, te, aux) in enumerate(folds):
            scaled = (scaled[0], view, scaled[2])
            lab = alternatives[mode].copy() if mode in alternatives else labels(delta, mode)
            if mode == "opening":
                aux = aux[full[aux]]
            if mode == "shuffle":
                rng = np.random.default_rng(1515 + fold)
                for group in (True, False):
                    use = aux[full[aux] == group]
                    lab[use] = rng.permutation(lab[use])
                    assert lab[use].sum() == (delta[use] > 0).sum()
            extra = torch.tensor(lab, device="cuda", dtype=torch.float32)
            a = torch.tensor(aux, device="cuda")
            contrast = contrast_builder(d, h, y, tr, fold) if contrast_builder and mode != "sign" else None
            for i, seed in enumerate(seeds):
                pred[i, te.cpu().numpy()] = fit(scaled, t, w, tr, te, a, extra, seed, mode, factory, shares, contrast)
            print(mode, fold, flush=True)
        del view, scaled
        assert np.isfinite(pred).all()
        if mode == "off" and seeds == SEEDS:
            np.testing.assert_allclose(pred, reference, atol=1e-6, rtol=0)
        np.save(DEST / f"{prefix}-{mode}.npy", pred)


if __name__ == "__main__":
    main()
