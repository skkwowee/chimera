"""Retrieve distinct historical rounds and optimally align five players per team."""

import itertools
import sys

import numpy as np
import pandas as pd
import torch
from history16 import OUT, development, folds, history, load_forecasts, make_blocks, windows
from reliability16 import score
from social16 import peer_index

# isort: split
from firstweight15 import interval
from swing15 import weights


def pairwise(v, q, k):
    a = v[q][:, None]
    b = v[k]
    return (
        a.square().sum(-1, keepdim=True) + b.square().sum(-1).unsqueeze(-2) - 2 * a @ b.transpose(-2, -1)
    ).clamp_min(0) / v.shape[-1]


def assign(cost, perm):
    # Each column is one permutation matrix. Enumerate all 5! matches on each side.
    return (cost.flatten(-2) @ perm).amin(-1).mean(-1) / 5


def matches(c, rounds, tr, q):
    dist = torch.cdist(c[q], c[tr]).square() / c.shape[-1]
    ids = rounds[tr].expand(len(q), -1)
    best = dist.new_full((len(q), int(ids.max()) + 1), torch.inf)
    best.scatter_reduce_(1, ids, dist, "amin")
    val, r = best.topk(128, largest=False)
    chosen = torch.full(best.shape, len(tr), dtype=torch.long, device=c.device)
    ix = torch.arange(len(tr), device=c.device).expand_as(ids)
    chosen.scatter_reduce_(1, ids, torch.where(dist == best.gather(1, ids), ix, len(tr)), "amin")
    k = tr[chosen.gather(1, r)]
    assert torch.equal(r, rounds[k]) and torch.isfinite(val).all()
    return val, k


def features(v, tr):
    std, mean = torch.std_mean(v[tr], dim=0, unbiased=False)
    return ((v - mean) / std.clamp_min(0.05)).clamp(-3, 3)


def compute(d, h, r, test, maps):
    dev, _, _ = load_forecasts()
    a, _, z = history(d, h, r)
    peer = peer_index(z[:, :, -1] > 0)
    b = make_blocks(d, h, r)
    c = np.column_stack([b["state"][:, :16], b["phase"][:, :10], b["state"][:, 19], b["route"]])
    rounds = pd.factorize(pd.MultiIndex.from_frame(d[["series", "demo", "round"]]))[0]
    device = "cpu" if test else "cuda"
    perm = torch.eye(5)[list(map(list, itertools.permutations(range(5))))].flatten(1).T.contiguous().to(device)
    c, z, a, rounds, peer, y = [
        torch.tensor(v, device=device)
        for v in (c.astype(np.float32), z, a, rounds, peer, d.win.to_numpy().astype(np.float32))
    ]
    result = {k: np.full(len(dev), np.nan) for k in ["context", "role", "person", "peer", "unlinked", "mean"]}
    for f, name, tr, te in folds(d, maps):
        assert not np.intersect1d(d.series.iloc[tr], d.series.iloc[te]).size
        train = torch.tensor(tr.copy(), device=device)
        context = features(c, train)
        # Give roster and objective status extra influence on the shortlist.
        context[:, [0, 5, 15, 26]] *= 3

        def players(v, train=train):
            x = v[train].flatten(0, 1)
            std, avg = torch.std_mean(x, dim=0, unbiased=False)
            return ((v - avg) / std.clamp_min(0.1)).clamp(-3, 3).reshape(len(d), 2, 5, -1)

        state = players(z)
        state[:, :, :, -1] *= 3
        act = players(a)
        swapped = act.flatten(1, 2).gather(1, peer[:, :, None].expand(-1, -1, a.shape[2])).reshape_as(act)
        team = act.mean(2)
        for q in torch.tensor(te.copy(), device=device).split(8 if test else 96):
            dist, k = matches(context, rounds, train, q)
            s = pairwise(state, q, k)
            u = pairwise(act, q, k)
            v = pairwise(swapped, q, k)
            role = assign(s, perm)
            costs = dict(
                context=dist,
                role=dist + role,
                person=dist + assign(s + u, perm),
                peer=dist + assign(s + v, perm),
                unlinked=dist + role + assign(u, perm),
                mean=dist + role + (team[q][:, None] - team[k]).square().mean((-1, -2)),
            )
            if test:
                from scipy.optimize import linear_sum_assignment

                exact = []
                for matrix in (s + u)[0, 0].numpy():
                    exact.append(matrix[linear_sum_assignment(matrix)].mean())
                np.testing.assert_allclose(np.mean(exact), float((costs["person"] - dist)[0, 0]), atol=1e-5)
                assert (costs["unlinked"] <= costs["person"] + 1e-5).all()
                assert all(len(np.unique(row)) == 128 for row in rounds[k].numpy())
                print("Checked optimal assignments, unique rounds and training isolation")
                return
            for mode, cost in costs.items():
                # Rank weighting gives every mode exactly the same effective sample size.
                order = cost.argsort(1)
                w = (-torch.arange(128, device=device) / 32).softmax(0)
                result[mode][q.cpu().numpy()] = (y[k].gather(1, order) @ w).cpu().numpy()
        print(f, name, flush=True)
    assert all(np.isfinite(v).all() for v in result.values())
    return result


def main(test):
    torch.set_num_threads(2)
    d, h, r, _ = development()
    dev, _, _ = load_forecasts()
    _, groups = windows(dev, h)
    quiet = dev[groups["quiet"]]
    first = quiet.sort_values("seconds").drop_duplicates(["series", "demo", "round"])
    rows = []
    for split in ["teams", "maps"]:
        p = compute(d, h, r, test, split == "maps")
        if test:
            return
        p["base"] = np.load(OUT / f"bridge-{split}-local.npz")["base"]
        for k in ["peer", "role", "unlinked"]:
            p["delta_" + k] = np.clip(p["base"] + 0.1 * (p["person"] - p[k]), 0, 1)
        np.savez(OUT / f"retrieve-{split}-local.npz", **p)
        for sample, frame in dict(
            all=dev, first=first, quiet=quiet, stable=dev[groups["stable"]], changed=dev[groups["changed"]]
        ).items():
            ix = dev.index.get_indexer(frame.index)
            w = weights(frame) if sample != "quiet" else np.full(len(frame), 1 / len(frame))
            y = frame.win.to_numpy()
            for k in p:
                if k == "person":
                    continue
                a, b = ("base", k) if k.startswith("delta") else (k, "person")
                old = (p[a][ix] - y) ** 2
                new = (p[b][ix] - y) ** 2
                stats = score(p[b][ix], y, w)
                rows.append(
                    dict(
                        split=split,
                        sample=sample,
                        windows=len(ix),
                        control=a,
                        recipe=b,
                        reference=w @ old,
                        brier=w @ new,
                        ece=stats["ece"],
                        auc=stats["auc"],
                        **interval(frame, w, old - new),
                    )
                )
    out = pd.DataFrame(rows)
    assert len(out) == 90
    np.testing.assert_allclose(out.reference - out.brier, out.gain, atol=1e-9)
    out.to_csv(OUT / "retrieve.csv", index=False)
    print(out[out["sample"] == "all"].round(6).to_string(index=False))


if __name__ == "__main__":
    main("--test" in sys.argv)
