"""Five mutually exclusive outcomes at +5s, including round end for either side."""

import json

import numpy as np
import pandas as pd
import torch
from expand import ROOT, SEEDS, load, split
from next_balance import fit, targets
from score import compare, summarize

DEST = ROOT / "endpoint"
KINDS = ["state", "static_rel", "relational"]


def labels(d, a, live):
    np.testing.assert_array_equal(a.idx, d.index)
    assert (a.remaining > 0).all()
    np.testing.assert_array_equal(a.ended, a.remaining <= 320)
    counts = live.reshape(-1, 2, 5).sum(2)
    now = a[["now2", "now3"]].to_numpy()
    np.testing.assert_array_equal(counts, now)
    y = np.full(len(d), -1, dtype=int)
    end = a.ended.to_numpy()
    y[end] = d.win.to_numpy()[end] + 3
    nxt = a[["next2", "next3"]].to_numpy()
    take = (~end) & np.isfinite(nxt).all(1)
    delta = nxt[take] - counts[take]
    y[take] = 1 + np.sign(delta[:, 0] - delta[:, 1])
    earlier = targets(d, live)
    ok = earlier >= 0
    np.testing.assert_array_equal(y[ok], earlier[ok])
    return y


def main():
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    d, _, _, inp, full = load(device)
    y = labels(d, pd.read_csv(DEST / "labels.csv"), inp[-1].cpu().numpy())
    target = torch.tensor(y, device=device)
    probs = np.zeros((len(d), len(KINDS), 5))
    for fold in range(8):
        tr, te = split(d, fold)
        tr, te = [torch.tensor(x[y[x] >= 0], device=device) for x in [tr, te]]
        for k, name in enumerate(KINDS):
            for seed in SEEDS:
                path = DEST / f"{name}-{seed}-{fold}.npz"
                if not path.exists():
                    pred = fit(name, seed, tr, te, inp if name == "state" else full, target, classes=5)
                    np.savez(path.with_suffix(".tmp.npz"), idx=te.cpu().numpy(), p=pred)
                    path.with_suffix(".tmp.npz").replace(path)
                with np.load(path) as z:
                    np.testing.assert_array_equal(z["idx"], te.cpu().numpy())
                    probs[z["idx"], k] += z["p"] / len(SEEDS)
            print(fold, name, len(tr), len(te), flush=True)
    ok = (d.fold >= 0) & (y >= 0)
    p = probs[ok]
    np.testing.assert_allclose(p.sum(2), 1, atol=1e-6)
    obs = y[ok]
    result = dict(
        missing=int(((d.fold >= 0) & (y < 0)).sum()), windows=len(obs), counts=np.bincount(obs, minlength=5).tolist()
    )
    np.savez_compressed(DEST / "held.npz", idx=np.flatnonzero(ok), p=p, y=obs)
    for task, loss in [
        ("five_class", ((p - np.eye(5)[obs, None, :]) ** 2).sum(2)),
        ("round_end", (p[:, :, 3:].sum(2) - (obs >= 3)[:, None]) ** 2),
    ]:
        frame = d[ok].copy()
        frame[KINDS] = loss
        t = summarize(frame, KINDS)
        result[task] = dict(brier=t.mean().to_dict(), contrasts={k: compare(t, k, "relational") for k in KINDS[:-1]})
    (DEST / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(result)


if __name__ == "__main__":
    main()
