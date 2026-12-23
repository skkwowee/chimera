"""Forecast trader identity for every hypothetical directed first duel.
Fit conditional ranks only on returns in the training split. Held-out
edge and trader identities are never used to select a forecast."""

import numpy as np
from crocoitebearingnet16 import CACHE, degrees, events
from crocoitecostnet16 import rotate
from crocoiteopalpeek16 import RAY, ROOT, development, edges, g, sample, targets, update
from crocoiteripostetrade16 import identify
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

FILE = ROOT / "crocoiteberylrank-reply-local.npz"


def inputs(z, b):
    s = b["s"]
    x = z["x"][s, 8]
    live = x[:, :, 5] > 0
    perm = rotate(live)
    p, w = edges()
    i, e = np.where(b["valid"])
    a = p[e, None]
    v = w[e, None]
    j = i[:, None]
    who = v // 5 * 5 + np.arange(5)
    ok = live[j, who] & (who != v)
    distance = np.linalg.norm(x[j, who, :3] - x[j, a, :3], axis=2)
    with np.load(CACHE) as cache:
        idx = np.searchsorted(cache["s"], s)
        np.testing.assert_array_equal(cache["s"][idx], s)
        route = cache["route"][idx[j], who, a]
        partner = cache["route"][idx[j], who, v]
    dist = np.stack(
        [np.log1p(distance), np.exp(-distance / 500), np.log1p(route), np.exp(-route / 500), np.exp(-partner / 500)], 2
    )
    angle = degrees(x)
    look = np.exp(-angle[j, who, a] / 15)
    back = np.exp(-angle[j, a, who] / 15)
    line = z["view"][s[j], 7, who, a]
    pose = np.stack([look, back, line, line * look, x[j, who, 5] / 100, x[j, who, 14] > 0], 2)
    clock = (z["r"][s, None].astype(np.int64) * 100 + np.arange(10)) * 10**7 + z["t"][s, None]
    count = events(z)
    stream = np.stack([count(k, 16, 32, clock) for k in ("shot", "step", "give", "take")], 2)
    noise = stream[j, who]
    with np.load(RAY) as f:
        np.testing.assert_array_equal(s, f["s"])
        rays = f["out"]
    motion = x[:, :, :3] - z["x"][s, 7, :, :3]
    motion[:, :, 2] = 0
    motion *= np.minimum(1, 32 / np.linalg.norm(motion, axis=2, keepdims=True).clip(1))

    def projected(mode):
        fields = []
        target = perm[j, a] if mode == "wrong" else a
        for k, t in enumerate((1, 2, 4)):
            future = x.copy()
            future[:, :, :3] += motion * t * (-1 if mode == "reverse" else 1)
            access = rays[j, who, target, int(mode == "reverse"), k]
            ready = np.exp(-degrees(future)[j, who, target] / 15) * access * (x[j, who, 14] <= 0)
            fields.extend([access, ready])
        return np.stack(fields, 2)

    def make(mode):
        pieces = [dist]
        if mode != "range":
            pieces.append(pose)
        if mode in ("project", "wrong", "reverse", "sound"):
            pieces.append(projected(mode))
        if mode == "sound":
            pieces.append(noise)
        return np.concatenate(pieces, 2).astype("f")

    return i, e, ok, make


def train(x, ok, slot, tr, te):
    result = np.zeros(ok.shape, "f")
    for a, b in zip(tr, te, strict=True):
        obs = x[a][ok[a]].astype(float)
        mean = obs.mean(0)
        scale = obs.std(0).clip(0.05)
        rows = ((x[a] - mean) / scale).clip(-5, 5)
        label = np.eye(5)[slot[a]]

        def objective(beta, rows=rows, label=label, valid=ok[a]):
            logits = rows @ beta - 1000 * (~valid)
            value = logsumexp(logits, axis=1).sum() - (logits * label).sum() + 5 * (beta @ beta)
            grad = ((softmax(logits, axis=1) - label)[:, :, None] * rows).sum((0, 1)) + 10 * beta
            return value, grad

        opt = minimize(objective, np.zeros(x.shape[2]), jac=True, method="L-BFGS-B")
        assert opt.success
        z = ((x[b] - mean) / scale).clip(-5, 5)
        result[b] = softmax(z @ opt.x - 1000 * (~ok[b]), axis=1) * ok[b]
    np.testing.assert_allclose(result.sum(1), ok.any(1).astype(float), atol=1e-6)
    return result


def main():
    z = sample()
    d = development()[0]
    b, _ = update(z, targets(z), 32)
    identify(z, b)
    i, e, ok, make = inputs(z, b)
    s = b["s"]
    slot = b["trader"][i]
    observed = b["firstedge"][i] == e
    rapid = observed & (b["branch"][i] == 1)
    slow = observed & (b["branch"][i] == 2)
    print(len(i), rapid.sum(), slow.sum(), (rapid & (ok.sum(1) > 1)).sum(), flush=True)
    assert ok[np.where(rapid | slow)[0], slot[rapid | slow]].all()
    out = dict(s=s, i=i, e=e, ok=ok, slot=b["trader"])
    for mode in ("range", "pose", "project", "reverse", "wrong", "sound", "broad"):
        x = make("project" if mode == "broad" else mode)
        select = (rapid | slow) if mode == "broad" else rapid
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            out[split + "_" + mode] = train(x, ok, slot, tr[:, s[i]] & select, te[:, s[i]])
        print(mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
