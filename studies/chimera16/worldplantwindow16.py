"""Short-horizon plant supervision after an opener. Development only."""

from functools import partial

import numpy as np
import torch
from history16 import DEST
from scipy.special import expit
from worldopenerbomb16 import assign, compare, evaluate, locate, main, study


def aux(x, y, plant, train, fold, use):
    def gpu(z):
        return torch.as_tensor(z, dtype=torch.float32, device="cuda")

    n, d = x.shape
    result = np.zeros((n, 3, 2))
    rng = np.random.default_rng(15)
    for start in range(0, len(train), 10):
        tr = train[start : start + 10]
        m = len(tr)
        fi, ids = np.where((np.arange(start, start + m)[:, None] == fold) & use)
        assert not tr[fi, ids].any()
        shuffled = np.tile(plant, (m, 3, 1))
        for i, row in enumerate(tr):
            for team in (0, 1):
                sel = np.flatnonzero(row & (x[:, 1] == team))
                shuffled[i, 2, sel] = plant[rng.permutation(sel)]
        targets = gpu(np.stack([np.broadcast_to(y, shuffled.shape), shuffled], 3).reshape(-1, n, 2))
        w = gpu(tr / tr.sum(1, keepdims=True))
        mu = w @ gpu(x)
        sd = (w @ gpu(x).square() - mu.square()).clamp_min(0.0025).sqrt()
        z = ((gpu(x)[None] - mu[:, None]) / sd[:, None]).clamp(-5, 5).repeat_interleave(3, 0)
        weights = w.repeat_interleave(3, 0)[:, :, None] * gpu([[1, 0], [1, 0.5], [1, 0.5]]).repeat(m, 1)[:, None]
        for seed in (16, 17, 18):
            torch.manual_seed(seed)

            def param(a, m=m):
                return torch.nn.Parameter(a.expand(3 * m, -1, -1).clone())

            a = param(torch.randn(1, d, 12, device="cuda") / np.sqrt(d))
            b = param(torch.zeros(1, 1, 12, device="cuda"))
            c = param(torch.randn(1, 12, 2, device="cuda") * 0.05)
            bias = param(gpu([1.0, -1.8])[None, None])
            opt = torch.optim.AdamW([a, b, c, bias], lr=0.02, weight_decay=0.05)
            for _ in range(24):
                logits = torch.nn.functional.silu(z @ a + b) @ c + bias
                loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction="none")
                opt.zero_grad(set_to_none=True)
                (loss * weights).sum().backward()
                opt.step()
            with torch.no_grad():
                p = (torch.nn.functional.silu(z @ a + b) @ c + bias).sigmoid()
                result[ids] += p.reshape(m, 3, n, 2)[fi, :, ids].cpu().numpy() / 3
    return result


def audit(
    rows,
    calls,
    t,
    ix,
    k,
    q,
    team,
    enemy,
    full,
    d,
    r,
    use,
    split,
    train,
    fold,
    model,
    truth,
    win,
    rich,
    *,
    extension=None,
):
    elapsed = t["clock"][ix]
    x = t["now"][ix]
    live = x[:, :, 5] > 0
    pre = ~x[:, :, 13].any(1)
    dt = np.full(len(q), np.nan)
    for (s, m), ids in d.iloc[r].groupby(["series", "demo"]).indices.items():
        path = DEST / "clock_local" / f"{s}_{m}.npy"
        dt[ids] = np.load(path)[d.iloc[r[ids]]["round"].to_numpy() - 1, 0] - elapsed[ids] * 64
    np.testing.assert_array_equal(dt <= 0, ~pre)
    plant = (dt > 0) & (dt <= 960)
    use = use & pre
    train = train & pre
    model = partial(model, train=train)
    assert not train[:, ~pre].any()
    carrier, drop, dist = locate(d, r, t, ix)
    route = np.where(live[:, :, None], dist[:, :10], 1e6)
    ts, ct = [np.sort(z, axis=1) for z in (route[:, :5], route[:, 5:])]

    def totals(x):
        return x[:, :, [5, 6, 7]].sum(1) / np.array([100, 100, 4500])

    opener = x[q, k]
    diff = totals(np.concatenate([team, opener[:, None]], 1)) - totals(enemy)
    base = np.c_[np.ones(len(q)), k < 5, elapsed / 100, opener[:, 5] / 100, opener[:, 7] / 4500, diff]
    side = np.where(k < 5, 1.0, -1.0)
    held = carrier >= 0
    known = held | drop
    other = (carrier[:, None] + np.arange(1, 6)) % 5
    peer = other[q, live[q[:, None], other].argmax(1)]
    assert (peer[held] != carrier[held]).all()

    def fields(b, defender):
        def gap(i):
            return np.tanh((defender[:, i] - ts[:, i]) / 900).max(1)

        front = np.c_[gap(0), np.exp(-ts[:, 0].min(1) / 900)]
        backup = np.c_[front, gap(1), np.exp(-ts[:, 1].min(1) / 900)]
        status = np.c_[backup, held, drop]
        site = b.argmin(1)
        info = np.c_[
            np.exp(-b.min(1) / 900), np.tanh((defender[q, 0, site] - b.min(1)) / 900), np.exp(-ts[q, 1, site] / 900)
        ]
        return front, backup, status, np.c_[status, info * known[:, None]]

    front, backup, status, bomb = fields(dist[:, 10], ct)
    wrong = fields(dist[:, 10], ct[:, :, ::-1])[-1]
    substitute = fields(np.where(held[:, None], dist[q, peer], dist[:, 10]), ct)[-1]
    bank = dict(
        base=base[:, :0],
        margin=front[:, :1],
        front=front,
        backup=backup,
        status=status,
        bomb=bomb,
        wrong=wrong,
        peer=substitute,
    )
    if extension is not None:
        return extension(
            rows, calls, t, ix, k, q, d, r, use, split, train, fold, model, win, rich, dt, base, bomb, side, route, live
        )
    scores = {}
    for name, features in bank.items():
        z = np.c_[base, features]
        p = expit((z * model(z, 0.998 * plant + 0.001, q)[fold]).sum(1))
        val = np.c_[base, side[:, None] * features]
        target = 0.998 * win + 0.001
        direct = expit((val * model(val, target, q)[fold]).sum(1))
        co = model(np.c_[val, truth.sum(2)], target, q)[fold]
        raw = (val * co[:, :-4]).sum(1)
        integrated = expit(raw) + ((expit(raw[:, None] + co[:, -4:]) - expit(raw)[:, None]) * rich.sum(2)).sum(1)
        scores[name] = np.c_[(p - plant) ** 2, (direct - win) ** 2, (integrated - win) ** 2]
        for cutoff in [0.25, 0.5]:
            take = use & (p >= cutoff)
            ok = take & plant
            calls.append(
                dict(
                    split=split,
                    model=name,
                    threshold=cutoff,
                    reads=use.sum(),
                    plants=(plant & use).sum(),
                    expected=p[use].sum(),
                    calls=take.sum(),
                    correct=ok.sum(),
                    false=(take & ~plant).sum(),
                    forecast=p[take].sum(),
                    five=(ok & (dt >= 320)).sum(),
                )
            )
    tests = [("margin", "base"), ("front", "margin"), ("backup", "front"), ("status", "backup")] + [
        ("bomb", key) for key in ["status", "wrong", "peer", "base"]
    ]
    compare(rows, d, r, use, 64, "objective", split, scores, tests, ["plant", "winner", "integrated"])
    pred = aux(np.c_[base, bomb], win, plant, train, fold, use)
    results = {name: ((pred[:, j, 0] - win) ** 2)[:, None] for j, name in enumerate(["direct", "aux", "sham"])}
    results["base"] = scores["base"][:, 1:2]
    compare(
        rows,
        d,
        r,
        use,
        64,
        "training",
        split,
        results,
        [("aux", "direct"), ("aux", "sham"), ("aux", "base")],
        ["winner"],
    )
    print(split, calls[-6], flush=True)


if __name__ == "__main__":
    main(
        partial(
            study, analysis=partial(evaluate, extension=partial(assign, extension=audit)), prefix="worldplantwindow16"
        )
    )
