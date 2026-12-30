"""Shared sightline supervision versus explicit sightline predictions. Development only."""

from copy import deepcopy

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn.functional import binary_cross_entropy_with_logits as bce
from worldopenhandoff16 import OUT, degrees, main


def compare(
    d,
    now,
    age,
    k,
    stop,
    e,
    a,
    b,
    eligible,
    new,
    base,
    probes,
    *,
    weights=False,
    private=False,
    replicate=False,
    offsets=None,
):
    project = offsets is not None
    private = private or replicate or project
    seeds = tuple(range(19, 25)) if replicate or project else (16, 17, 18)
    n = len(d)
    hp = now[:, :, 5] / 100
    live = hp > 0
    same = np.arange(10) // 5 == k[:, None] // 5
    assert len(e) == 40 * n and eligible.sum() == 68981
    with np.load(OUT / "popfire-local.npz") as f:
        events = f["events"]
    victim = np.zeros((n, 10))
    for h, (row, t, plant) in enumerate(zip(d.trigger_row, d.trigger_tick, d.trigger_plant, strict=True)):
        if stop[h] > 320 or t + stop[h] >= plant:
            continue
        lo, hi = np.searchsorted(events[:, 0], [row, row + 1])
        _, tick, _, v, _, kind, _ = events[lo:hi].T
        use = (kind == 1) & (tick == t + stop[h]) & (v >= 0) & (v < 10)
        victim[h, v[use]] = 1
    assert not victim[~live].any()
    assert victim.any(1).sum() == 1057
    win = d.win.to_numpy() == (k >= 5)
    order = np.argsort(e * 100 + b * 10 + a)
    # Five possible opponents per target, with padding masked out.
    index = np.zeros((n, 10, 5), int)
    valid = np.zeros_like(index, bool)
    group = e[order] * 10 + b[order]
    col = np.arange(len(e)) - np.searchsorted(group, group)
    index[e[order], b[order], col] = order
    valid[e[order], b[order], col] = True

    def tensor(z):
        return torch.as_tensor(z, device="cuda", dtype=torch.float32)

    z = np.c_[base[:, 1:], probes[:, 0, :2].reshape(len(e), -1), hp[e, a], hp[e, b]]
    inputs = tensor(z[index])
    alignment = {}
    if project:
        alignment["aim"] = tensor(base[:, 4][index])
        for j, key in enumerate(("forward", "reverse", "peer")):
            pose = now.copy()
            pose[:, :, :3] += offsets[:, :, j, 0]
            alignment[key] = tensor(np.exp(-degrees(pose)[e, a, b] / 16)[index])
        np.testing.assert_allclose(np.exp(-degrees(now)[e, a, b] / 16), base[:, 4])
    mask = tensor(valid)
    blocked = tensor(valid & eligible[index])
    current = (mask - blocked).sum(2, keepdim=True)
    assert current.sum().item() == len(e) - eligible.sum()
    truth = tensor((new < 99)[index])
    teams = tensor(np.stack([live & same, live & ~same], axis=1))
    actor = tensor(np.stack([hp, same, np.arange(10) == k[:, None], now[:, :, 14].clip(0, 2)], axis=2))
    context = tensor(
        np.column_stack(
            [age / 6400, k >= 5]
            + [
                (now[:, :, c] * m).sum(1) / scale
                for m in (live & same, live & ~same)
                for c, scale in [(5, 100), (6, 100), (7, 5000), (14, 3)]
            ]
        )
    )
    y = tensor(victim)
    w = tensor(win)

    peer = np.tile(np.arange(10), (n, 1))
    for team in (live & same, live & ~same):
        size = team.sum(1)[0]
        slots = np.where(team)[1].reshape(n, size)
        peer[np.arange(n)[:, None], slots] = np.roll(slots, 1, axis=1)
    assert (peer[live] != np.where(live)[1]).all()
    peer = torch.as_tensor(peer, device="cuda")
    changed = []

    def train(train_idx, mode, seed, test):
        architecture, _, task = mode.partition("_") if private else ("shared", "", mode)
        torch.manual_seed(seed)
        enc = nn.Sequential(nn.Linear(z.shape[1], 12), nn.SiLU()).cuda()
        line = nn.Linear(12, 1).cuda()
        casualty = nn.Linear(17, 1).cuda()
        winner = nn.Linear(44, 1).cuda()
        net = nn.ModuleList([enc, line, casualty, winner])
        interaction = nn.Linear(2, 1, bias=False).cuda()
        nn.init.zeros_(interaction.weight)
        net.append(interaction)
        if architecture == "private":
            branch = deepcopy(enc)
            net.append(branch)
        elif architecture == "twin":
            branch = nn.Sequential(nn.Linear(z.shape[1], 12), nn.SiLU()).cuda()
            net.append(branch)

        def pool(raw):
            if not private:
                return (raw * mask[..., None]).amax(2)
            peak = raw.masked_fill(~mask[..., None].bool(), -torch.inf).amax(2)
            return peak.masked_fill(~teams.sum(1).bool()[..., None], 0)

        scale = dict(light=0.2, light_aux=0.2, hp=0.2, swap=0.2, isolated=0.0).get(mode, 1.0)
        opt = torch.optim.AdamW(net.parameters(), lr=0.025, weight_decay=0.05)
        tr = tensor(train_idx)
        for step in range(61):
            hidden = enc(inputs)
            if architecture == "twin":
                hidden = (hidden + branch(inputs)) / 2
            routed = hidden if scale == 1 else hidden.detach() + scale * (hidden - hidden.detach())
            logits = line(routed).squeeze(-1) - 4
            forecast = logits.sigmoid().detach() * blocked
            peak = pool(hidden)
            feature = forecast.sum(2, keepdim=True) * float(task not in ("direct", "auxiliary", "light_aux"))
            if task == "current":
                feature = current
            players = torch.cat([actor, peak, feature], 2)
            risk_feature = torch.zeros_like(feature) if project and task != "explicit" else feature
            risk_input = (
                torch.cat([actor, pool(branch(inputs)), risk_feature], 2) if architecture == "private" else players
            )
            risk = casualty(risk_input).squeeze(-1) - 2.5
            outcome = winner(torch.cat([context, (teams @ players).flatten(1)], 1)).squeeze(-1)
            if task in alignment:
                aligned = (forecast * alignment[task]).sum(2, keepdim=True)
                outcome = outcome + interaction((teams @ aligned).squeeze(-1)).squeeze(-1)
            if mode in ("hp", "swap"):
                value = feature.squeeze(-1)
                rotated = value.gather(1, peer)
                if step == 60:
                    torch.testing.assert_close(teams @ value[..., None], teams @ rotated[..., None])
                    diff = teams @ ((value - rotated) * (1 - actor[:, :, 0]))[..., None]
                    change = (diff.abs().squeeze(-1) > 1e-5).any(1).cpu().numpy()
                    if mode == "hp":
                        changed.extend(change[test])
                aligned = rotated if mode == "swap" else value
                weighted = teams @ (aligned * (1 - actor[:, :, 0]))[..., None]
                outcome = outcome + interaction(weighted.squeeze(-1)).squeeze(-1)
            if step == 60:
                return [p.detach().sigmoid().cpu().numpy() for p in (logits, risk, outcome)]
            l = bce(logits, truth, weight=blocked * tr[:, None, None], reduction="sum") / tr.sum()
            c = bce(risk, y, weight=teams.sum(1) * tr[:, None], reduction="sum") / tr.sum()
            v = bce(outcome, w, weight=tr, reduction="sum") / tr.sum()
            if step == 0 and architecture == "private":
                assert all(
                    g is None
                    for g in torch.autograd.grad(c, tuple(enc.parameters()), allow_unused=True, retain_graph=True)
                )
                assert all(
                    g is None
                    for g in torch.autograd.grad(
                        v + l, tuple(branch.parameters()), allow_unused=True, retain_graph=True
                    )
                )
            loss = v + c + float(task != "direct") * l
            opt.zero_grad()
            loss.backward()
            opt.step()

    series = d.series.to_numpy()
    ids = np.unique(series, return_inverse=True)[1]
    counts = np.bincount(ids)
    sample = np.random.default_rng(16).integers(len(counts), size=(3000, len(counts)))
    rows = []
    for split, fold in [("series", ids % 5), ("maps", np.unique(d["map"], return_inverse=True)[1])]:
        results = {}
        changed.clear()
        modes = (
            ("direct", "explicit", "light_aux", "light", "isolated", "hp", "swap")
            if weights
            else ("direct", "auxiliary", "explicit")
        )
        if private:
            modes = (
                "shared_direct",
                "shared_explicit",
                "private_direct",
                "private_auxiliary",
                "private_explicit",
                "twin_explicit",
            )
        if replicate:
            modes = ("private_direct", "private_auxiliary", "private_current", "private_explicit")
        if project:
            modes = tuple("private_" + t for t in ("direct", "explicit", "winner", "aim", "forward", "reverse", "peer"))
        seed_results = {}
        for mode in modes:
            per_seed = np.full((len(seeds), n), np.nan)
            predictions = [np.zeros(tuple(q.shape)) for q in (truth, y, w)]
            for f in np.unique(fold):
                test = fold == f
                train_idx = ~np.isin(series, series[test])
                for idx, seed in enumerate(seeds):
                    for dest, p in zip(predictions, train(train_idx, mode, seed, test), strict=True):
                        dest[test] += p[test] / len(seeds)
                    per_seed[idx, test] = p[test]
            assert np.isfinite(per_seed).all()
            seed_results[mode] = ((per_seed - win) ** 2).mean(1)
            line, risk, outcome = predictions
            if project:
                if mode == "private_direct":
                    ref_risk = risk
                elif mode == "private_explicit":
                    ref_win = outcome
                else:
                    np.testing.assert_array_equal(risk, ref_risk)
                    if mode == "private_winner":
                        np.testing.assert_array_equal(outcome, ref_win)
            results[mode] = dict(casualty=(((risk - victim) ** 2) * live).sum(1) / 9, winner=(outcome - win) ** 2)
            if not mode.endswith("direct"):
                results[mode]["line"] = (
                    (((line - truth.cpu().numpy()) ** 2) * blocked.cpu().numpy()).sum((1, 2)) / eligible.sum() * n
                )
            print(split, mode, {key: v.mean() for key, v in results[mode].items()})
        if project:
            pairs = [("private_winner", "private_direct"), ("private_winner", "private_explicit")] + [
                ("private_forward", "private_" + t) for t in ("winner", "aim", "reverse", "peer")
            ]
        elif replicate:
            np.testing.assert_array_equal(
                results["private_direct"]["casualty"], results["private_auxiliary"]["casualty"]
            )
            pairs = [("private_explicit", ref) for ref in modes[:-1]]
        elif private:
            pairs = [(m, "shared_direct") for m in modes[1:]] + [
                ("private_explicit", "shared_explicit"),
                ("private_explicit", "private_direct"),
                ("private_explicit", "private_auxiliary"),
                ("private_explicit", "twin_explicit"),
            ]
        elif weights:
            assert len(changed) == n * 3
            pairs = [(m, "direct") for m in modes[1:]] + [
                ("light", "explicit"),
                ("light", "light_aux"),
                ("isolated", "light"),
                ("hp", "light"),
                ("hp", "swap"),
            ]
        else:
            pairs = [("auxiliary", "direct"), ("explicit", "direct"), ("explicit", "auxiliary")]
        for mode, ref in pairs:
            for task, baseline in results[ref].items():
                loss = results[mode][task]
                diff = loss - baseline
                sums = np.bincount(ids, weights=diff)
                lo, hi = np.quantile(sums[sample].sum(1) / counts[sample].sum(1), [0.025, 0.975])
                rows.append(
                    dict(
                        split=split,
                        model=mode,
                        reference=ref,
                        task=task,
                        rounds=n,
                        brier=loss.mean(),
                        baseline=baseline.mean(),
                        delta=diff.mean(),
                        low=lo,
                        high=hi,
                    )
                )
        if replicate or project:
            for row in rows:
                if row["split"] == split:
                    for idx, seed in enumerate(seeds):
                        row[f"winner_delta_seed_{seed}"] = (
                            seed_results[row["model"]][idx] - seed_results[row["reference"]][idx]
                        )
        if weights:
            for row in rows:
                if row["split"] == split:
                    row["hp_swap_change_fraction"] = np.mean(changed)
    name = "worldhandoffweight16" if weights else "worldhandoffvalue16"
    if private:
        name = "worldhandoffprivate16"
    if replicate:
        name = "worldhandoffreplicate16"
    if project:
        name = "worldhandoffproject16"
    pd.DataFrame(rows).to_csv(OUT / f"{name}_scores.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    import argparse
    from functools import partial

    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--weights", action="store_true")
    group.add_argument("--private", action="store_true")
    group.add_argument("--replicate", action="store_true")
    group.add_argument("--project", action="store_true")
    args = vars(parser.parse_args())
    project = args.pop("project")
    main(extension=partial(compare, **args), project=project)
