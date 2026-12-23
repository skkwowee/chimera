"""Nested branch-conditional calibration. Training labels select the
realized path only within outer training. Test predicts all paths."""

import numpy as np
from crocoiteagatestream16 import FILE as STREAM
from crocoiteazuritenest16 import FEED, ROOT, ROUTE, design, development, g, sample, solve, torch, units
from crocoitejasperprice16 import PRIOR, fields
from scipy.special import expit

FILE = ROOT / "crocoiteazuritebranch-local.npz"


def price(x, y, delta, path, tr, te, ix, all_paths):
    out = np.zeros((len(tr), len(ix)), dtype="f") if not all_paths else np.zeros(delta[ix].shape[:2], dtype="f")
    observed = units(delta[np.arange(len(path)), path])
    state = units(x)
    target = units(y)[None, :, None]
    for lo in range(0, len(tr), 10):
        sub = tr[lo : lo + 10]
        w = units(sub)[:, :, None]
        mu = w.transpose(1, 2) @ state / w.sum(1, keepdim=True)
        sd = (((state - mu) ** 2 * w).sum(1, keepdim=True) / w.sum(1, keepdim=True)).sqrt().clamp_min(0.025)
        z = torch.cat([torch.ones_like(w), ((state - mu) / sd).clamp(-5, 5)], 2)
        mat = torch.cat([z, observed.expand(len(w), -1, -1)], 2)
        beta = solve(mat, target, w, 120)
        j, r = np.where(te[lo : lo + 10][:, ix])
        if all_paths:
            k = z.shape[2]
            logits = z[j, ix[r], None] @ beta[j, :k] + units(delta[ix[r]]) @ beta[j, k:]
            out[r] = logits.squeeze(2).cpu().numpy()
        else:
            out[lo + j, r] = (mat[j, ix[r], None] @ beta[j]).flatten().cpu().numpy()
    return out


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    with np.load(FEED) as f, np.load(ROUTE) as sub, np.load(PRIOR) as bank, np.load(STREAM) as b:
        s = f["s"]
        ix = sub["ix"]
        for obj in (sub, bank, b):
            np.testing.assert_array_equal(s[ix], obj["s"])
        x = design(z, f, "sortless")
        delta, terminal = fields(f)
        series = d.iloc[z["r"][s]].groupby("series").ngroup().to_numpy()
        tags = np.random.default_rng(71).permutation(series.max() + 1)[series] % 4
        out = dict(s=s[ix], terminal=terminal[ix])
        y = f["y"][:, 4]
        path = f["path"]
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            train, test = tr[:, s], te[:, s]
            outer = price(x, y, delta, path, train, test, ix, True)
            result = (np.where(terminal[ix] >= 0, terminal[ix], expit(outer)) * bank[split]).sum(1)
            np.testing.assert_allclose(result, b[split + "_feed"], atol=2e-5)
            inner = np.zeros_like(train[:, ix], dtype="f")
            for k in range(4):
                keep = tags != k
                inner += price(x, y, delta, path, train & keep, train & ~keep, ix, False)
            out[split + "_inner"] = inner
            out[split + "_logits"] = outer
            print(split, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
