"""Matched five-role mixture forecasts in intact 5v4s. Development only."""

from functools import partial

import numpy as np
import torch
from scipy.special import expit
from worldallychoice16 import assign, compare, evaluate, main, study


def gpu(x):
    return torch.as_tensor(x, dtype=torch.float32, device="cuda")


def mixture(x, labels, win, train, fold, use, offset, steps):
    names = ["direct", "aux", "joint", "sham"]
    m = len(names)
    n, d = x.shape
    seeds = [16, 17, 18]
    result = np.zeros((n, m, 6))
    rng = np.random.default_rng(73)
    for start in range(0, len(train), 8):
        block = train[start : start + 8]
        count = len(block)
        held, ids = np.where((np.arange(start, start + count)[:, None] == fold[None]) & use[None])
        assert not block[held, ids].any()
        lab = np.broadcast_to(labels, (count, m, n, 5)).copy()
        for i, tr in enumerate(block):
            for side in (0, 1):
                sel = np.flatnonzero(tr & (x[:, 1] == side))
                lab[i, 3, sel] = labels[rng.permutation(sel)]
            np.testing.assert_array_equal(lab[i, 3, tr].sum(0), labels[tr].sum(0))
        lab = gpu(lab.reshape(-1, n, 5))
        wt = gpu(block / block.sum(1, keepdims=True))
        raw = gpu(x)
        mu = wt @ raw
        sd = (wt @ raw.square() - mu.square()).clamp_min(0.0025).sqrt()
        features = ((raw[None] - mu[:, None]) / sd[:, None]).clamp(-5, 5).repeat_interleave(m, 0)
        weight = wt.repeat_interleave(m, 0)
        prior = (gpu(offset[start : start + count]) @ raw.T).repeat_interleave(m, 0)
        mode = torch.arange(m, device="cuda").repeat(count)[:, None]
        for seed in seeds:
            torch.manual_seed(seed)

            def param(x, count=count):
                return torch.nn.Parameter(x.expand(count * m, -1, -1).clone())

            a = param(torch.randn(1, d, 16, device="cuda") / np.sqrt(d))
            b = param(torch.zeros(1, 1, 16, device="cuda"))
            c = param(torch.randn(1, 16, 10, device="cuda") * 0.05)
            bias = param(torch.zeros(1, 1, 10, device="cuda"))
            opt = torch.optim.AdamW([a, b, c, bias], lr=0.012, weight_decay=0.05)

            def forward(a=a, b=b, c=c, bias=bias, features=features, prior=prior):
                out = torch.nn.functional.silu(features @ a + b) @ c + bias
                logp = out[:, :, :5].log_softmax(-1)
                value = prior[:, :, None] + out[:, :, 5:] * 0.35
                return logp, value, (logp.exp() * value.sigmoid()).sum(-1)

            for _ in range(steps):
                logp, value, p = forward()
                marginal = torch.nn.functional.binary_cross_entropy(p, gpu(win).expand_as(p), reduction="none")
                conditional = torch.nn.functional.binary_cross_entropy_with_logits(
                    (value * lab).sum(-1), gpu(win).expand_as(p), reduction="none"
                )
                objective = torch.where(mode >= 2, conditional, marginal) - 0.5 * (mode > 0) * (lab * logp).sum(-1)
                opt.zero_grad(set_to_none=True)
                (weight * objective).sum().backward()
                opt.step()
            with torch.no_grad():
                logp, _, p = forward()
                out = torch.cat([p[:, :, None], logp.exp()], 2).reshape(count, m, n, 6)
                result[ids] += out[held, :, ids].cpu().numpy() / len(seeds)
    np.testing.assert_allclose(result[use, :, 1:].sum(2), 1, atol=1e-6)
    return dict(zip(names, result.transpose(1, 0, 2), strict=True))


def audit(rows, calls, t, ix, k, q, team, enemy, full, d, r, use, split, train, fold, model, truth, win, rich):
    x = t["now"][ix]
    opener = x[q, k]
    own = np.concatenate([team, opener[:, None]], axis=1)
    resources = (own[:, :, [5, 6, 7]].sum(1) - enemy[:, :, [5, 6, 7]].sum(1)) / np.array([100, 100, 4500])
    relative = np.c_[np.ones(len(q)), k < 5, t["clock"][ix] / 100, opener[:, 5] / 100, opener[:, 7] / 4500, resources]
    sign = np.where(np.arange(10) // 5 == k[:, None] // 5, 1, -1) * (x[:, :, 5] > 0)
    cues = np.log1p(t["cues"][ix, 0])
    active = np.c_[relative, cues[q, k], (cues * sign[:, :, None]).sum(1)]
    lines = t["wall"][ix] & ~t["smoke"][ix] & (x[:, :, 14, None] < 0.1)
    aim = lines * np.exp(-t["angle"][ix] / 16)
    foe = sign < 0
    grid = np.zeros_like(t["wall"])
    grid[t["e"], t["i"], t["j"]] = t["options"][:, 0, :, 2].any(1)
    path = grid[ix]
    scene = np.c_[
        active,
        (aim[q, k] * foe).max(1),
        (aim[q, :, k] * foe).max(1),
        (path[q, k] & foe).sum(1),
        (path[q, :, k] & foe).sum(1),
        full[:, :, :, 9:13].max((1, 2)),
        full[:, :, :, 11:13].sum((1, 2)),
    ]
    labels = np.c_[truth.sum(2), 1 - truth.sum((1, 2))]
    target = 0.998 * win + 0.001
    bank = {}
    for name, z in dict(relative=relative, cues=active, scene=scene).items():
        coef = model(z, target, q)
        baseline = expit((z * coef[fold]).sum(1))
        bank[name] = baseline
        co = model(np.c_[z, labels[:, :4]], target, q)[fold]
        raw = (z * co[:, :-4]).sum(1)
        bank[name + "Edge"] = expit(raw) + ((expit(raw[:, None] + co[:, -4:]) - expit(raw)[:, None]) * rich.sum(2)).sum(
            1
        )
    results = mixture(scene, labels, win, train, fold, use, coef, 32)
    early = mixture(scene, labels, win, train, fold, use, coef, 8)
    results.update({"short" + key: p for key, p in early.items()})
    event = {}
    for name, p in results.items():
        bank[name] = p[:, 0]
        event[name] = ((p[:, 1:] - labels) ** 2).sum(1)[:, None]
        for role in range(5):
            take = use & (p[:, 1 + role] >= 0.25)
            ok = take & (labels[:, role] == 1)
            calls.append(
                dict(
                    split=split,
                    model=name,
                    role=role,
                    reads=use.sum(),
                    actual=labels[use, role].sum(),
                    expected=p[use, 1 + role].sum(),
                    calls=take.sum(),
                    correct=ok.sum(),
                    false=(take & ~ok).sum(),
                    forecast=p[take, 1 + role].sum(),
                    half=(ok & (t["tags"][ix, 2] >= 96)).sum(),
                    wins=win[use].sum(),
                    predicted=p[use, 0].sum(),
                )
            )
    tests = [
        ("cues", "relative"),
        ("scene", "cues"),
        ("scene", "relative"),
        ("relativeEdge", "relative"),
        ("sceneEdge", "scene"),
        ("sceneEdge", "relativeEdge"),
        ("direct", "scene"),
        ("aux", "direct"),
        ("joint", "direct"),
        ("joint", "aux"),
        ("joint", "sham"),
        ("joint", "scene"),
        ("joint", "relative"),
        ("joint", "sceneEdge"),
    ]
    tests.extend(
        [
            ("shortjoint", "shortdirect"),
            ("shortjoint", "shortsham"),
            ("shortjoint", "relative"),
            ("shortjoint", "shortaux"),
            ("shortdirect", "direct"),
            ("shortjoint", "joint"),
        ]
    )
    compare(
        rows,
        d,
        r,
        use,
        64,
        "value",
        split,
        {name: ((p - win) ** 2)[:, None] for name, p in bank.items()},
        tests,
        ["winner"],
    )
    compare(
        rows,
        d,
        r,
        use,
        64,
        "sequence",
        split,
        event,
        [("joint", "sham"), ("joint", "aux"), ("shortjoint", "shortsham")],
        ["role"],
    )
    print(split, rows[-5], flush=True)


if __name__ == "__main__":
    main(
        partial(
            study, analysis=partial(evaluate, extension=partial(assign, extension=audit)), prefix="worldmatchedrole16"
        )
    )
