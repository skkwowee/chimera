"""Pyrolusite. Generate inner held casualty and round predictions.

Rebuild Tantalite Joint inside each development outer training panel.
Assign entire series to three deterministic inner groups, independent
of outcomes. The outer training exclusions apply to the union of all
three groups. Inner training excludes every series in its prediction
group. Clocks at impact, +1s and +2s feed the set model. Score and
fit conditional round prices at +2s. Predict all 1024 casualty sets
and average conditional prices over the forecast before summarizing.
No outer evaluation observations or outcomes enter these inner models.

To limit local storage, save each predicted win probability, each
team's chance of net gain, expected net change and sufficient causal
prefix information for the earlier-clock momentum calculation. The
word causal here refers only to the chronology of inputs. All of
these are spectator forecasts without causal interpretation.
"""

import time
from hashlib import sha256

import numpy as np
from columbitevalue16 import DELTA, momentum
from tantaliteprice16 import context, logistic, standard, values
from tantaliteset16 import (
    BATCH,
    BITS,
    IDS,
    OUT,
    SEEDS,
    STEPS,
    F,
    Five,
    design,
    development,
    features,
    groups,
    labels,
    read,
    tensor,
    torch,
)

FILE = OUT / "pyrolusitenest-inner-local.npz"
K = 3


def partition(frame):
    series = np.unique(frame.series)
    index = np.random.default_rng(1610).permutation(len(series)) % K
    return index[np.searchsorted(series, frame.series.to_numpy())]


def nested(train, code):
    # Order by outer fold, then inner block. Masks are over the
    # entire development grid and aligned to the original indices.
    mask = code[None, None, :] == np.arange(K)[None, :, None]
    return tuple((train[:, None, :] & b).reshape(-1, len(code)) for b in (~mask, mask))


def fit(x, live, truth, tr, te, key, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Five(len(tr), x.shape[-1], key)
    draws = tensor(np.stack([rng.choice(np.flatnonzero(a), (STEPS, BATCH)) for a in tr]))
    opt = torch.optim.AdamW(model.parameters(), lr=0.006, weight_decay=0.24, fused=True)
    avg = [torch.zeros_like(p) for p in model.parameters()]
    for step, h in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        logits = model(x[h], live[h])
        cost = F.cross_entropy(logits.flatten(0, 1), truth[h].flatten(), reduction="sum") / BATCH
        cost.backward()
        opt.step()
        if step >= STEPS // 2:
            with torch.no_grad():
                for v, p in zip(avg, model.parameters(), strict=True):
                    v.add_(p)
    model.eval()
    with torch.no_grad():
        for v, p in zip(avg, model.parameters(), strict=True):
            p.copy_(v / (STEPS // 2))
        length = te.sum(1).max()
        ix = tensor(np.stack([np.resize(np.flatnonzero(h), length) for h in te]))
        good = tensor(np.arange(length)[None] < te.sum(1)[:, None])
        result = []
        for h in ix.split(80, 1):
            result.append(model(x[h], live[h]).softmax(-1))
        return torch.cat(result, 1)[good]


def prices(z, inputs, tr, te):
    state, count, slot, events = inputs
    out = []
    for train, test in zip(tr, te, strict=True):
        x = standard(state, train)
        x[:, 26:] *= 0.5
        v = logistic(np.c_[x[train], events[train]], z["win"][train], penalty=125)
        off = (x[test] @ v[:-9])[:, None] + count[test] @ v[-9:-4]
        out.append(np.c_[off, slot[test] @ v[-4:]])
    return tensor(np.concatenate(out).astype("f"))


def report(q, terms):
    bit = tensor(BITS)
    ids = tensor(IDS)
    grid = terms[:, :36][:, ids] + terms[:, 36:] @ bit.T
    win = (grid.sigmoid() * q).sum(1)
    count = q @ tensor(np.eye(36, dtype="f")[IDS])
    return torch.cat([count, win[:, None]], 1).cpu().numpy()


def compact(z, a, mask):
    # A single input block contains complete demos. Summarize the
    # mass still feasible after the elapsed losses in an earlier call.
    v = np.zeros((len(a), 72))
    v[:, :36] = a[:, :36]
    v[:, 71] = a[:, 36]
    sub = {k: z[k][mask] for k in ("r", "tick", "live")}
    norm = v[:, :36].sum(1)
    np.testing.assert_allclose(norm, 1, atol=3.0e-6)
    return np.c_[
        v[:, 71],
        v[:, :36] @ (DELTA > 0),
        v[:, :36] @ (DELTA < 0),
        v[:, :36] @ DELTA,
        momentum(sub, v, 64),
        momentum(sub, v, 24),
        momentum(sub, v, 128),
    ].astype("f")


def main():
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    print(torch.cuda.get_device_name(), flush=True)
    z = read()
    d = development()[0]
    frame = d.iloc[z["r"]]
    idx, _ = labels(z)
    truth = tensor(idx)
    live = tensor(z["live"])
    hold = z["age"] == 128
    held = {k: v[hold] for k, v in z.items()}
    code = partition(frame)
    save = {k: held[k] for k in ("r", "tick")}
    save["inner"] = code[hold]
    state, body, danger = context(held, d)
    count, slot = values(held, body, danger)
    events = np.c_[count[np.arange(len(state)), IDS[idx[hold]]], (slot * BITS[idx[hold], :, None]).sum(1)]
    inputs = state, count, slot, events
    digest = sha256()
    x = design({k: tensor(a) for k, a in features(z)}, "joint")
    print("ready", round(time.monotonic() - start, 2), flush=True)
    for s, (train, test) in groups(d, dict(r=z["r"], frame=frame)):
        assert not (train & test).any()
        out = []
        for j in range(0, len(train), 18):
            outer = train[j : j + 18]
            tr, val = nested(outer, code)
            assert not (tr & val).any()
            np.testing.assert_array_equal((tr | val), np.repeat(outer, K, 0))
            np.testing.assert_array_equal(val.reshape(len(outer), K, -1).sum(1), outer)
            for a, b in zip(tr, val, strict=True):
                assert not set(frame.series.to_numpy()[a]) & set(frame.series.to_numpy()[b])
            te = val & hold
            assert te.any(1).all() and tr.any(1).all()
            torch.backends.cuda.matmul.allow_tf32 = True
            q = torch.stack([fit(x, live, truth, tr, te, "joint", seed) for seed in SEEDS]).mean(0)
            torch.backends.cuda.matmul.allow_tf32 = False
            v = prices(held, inputs, tr[:, hold], val[:, hold])
            batch = report(q, v)
            assert np.isfinite(batch).all()
            digest.update(batch.tobytes())
            del q, v
            # Reassemble each training panel in its original clock order.
            block, pos = np.where(val[:, hold])
            for no, m in enumerate(outer[:, hold]):
                take = np.flatnonzero(block // K == no)
                pick = take[np.argsort(pos[take])]
                np.testing.assert_array_equal(pos[pick], np.flatnonzero(m))
                out.append(compact(held, batch[pick], m))
            print(s, len(out), len(train), round(time.monotonic() - start, 2), flush=True)
        save[s] = np.concatenate(out)
        assert len(save[s]) == train[:, hold].sum()
    np.savez_compressed(FILE, **save, digest=digest.hexdigest())
    print(digest.hexdigest(), round(time.monotonic() - start, 2))


if __name__ == "__main__":
    main()
