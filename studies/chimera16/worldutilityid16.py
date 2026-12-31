"""Jointly forecast the returning player or no trade at +32. Development spectator only."""

import numpy as np
import pandas as pd
import torch
from worldfallback16 import OUT, cohort, degrees, events, rays, rotate
from worldutilitytrade16 import actions


def fit(x, u, i, y, masks, *, slots=10, conditional=False):
    # Conditional logit with a fixed zero logit for no trade, batched Newton refits.
    n = len(y)
    if conditional:
        assert (np.bincount(u, minlength=n) > 0).all()
        np.testing.assert_array_equal(np.bincount(u[y[u] == i], minlength=n), y != slots)
        masks = [(tr & (y != slots), te) for tr, te in masks]
        assert all(tr.any() for tr, _ in masks)
        assert (x[:, 0] == 1).all()
        x = x[:, 1:]
    z = torch.as_tensor(x, dtype=torch.float64, device="cuda")
    v = torch.as_tensor((y[u] == i).astype(float), device="cuda")
    g = torch.as_tensor(u, device="cuda")
    p = np.zeros((n, slots + 1))
    pad = torch.zeros((n, slots + 1), dtype=z.dtype, device=z.device)
    pad[:, slots] = 1
    penalty = torch.eye(z.shape[1], device=z.device, dtype=z.dtype) * 2
    if not conditional:
        penalty[0, 0] = 0.01
    for start in range(0, len(masks), 6):
        batch = masks[start : start + 6]
        weight = torch.as_tensor(np.stack([tr for tr, _ in batch]), device=z.device, dtype=z.dtype)
        beta = torch.zeros((len(batch), z.shape[1]), device=z.device, dtype=z.dtype)
        if not conditional:
            beta[:, 0] = -3
        for _ in range(30):
            rates = (beta @ z.T).exp()
            den = torch.full((len(batch), n), float(not conditional), device=z.device, dtype=z.dtype).index_add_(
                1, g, rates
            )
            pr = rates / den[:, g]
            grad = ((pr - v) * weight[:, g]) @ z + beta @ penalty
            features = pr[:, :, None] * z
            mu = features.new_zeros((len(batch), n, z.shape[1])).index_add_(1, g, features)
            h = (
                (features * weight[:, g, None]).transpose(1, 2) @ z
                - (mu * weight[:, :, None]).transpose(1, 2) @ mu
                + penalty
            )
            step = torch.linalg.solve(h, grad.unsqueeze(-1)).squeeze(-1)
            if grad.abs().max().item() < 1e-6:
                break
            beta -= step / step.abs().amax(1, keepdim=True).clamp_min(1)
        else:
            raise RuntimeError("Newton did not converge")
        for j, (_, te) in enumerate(batch):
            pad[g, torch.as_tensor(i, device=z.device)] = pr[j]
            pad[:, slots] = 0 if conditional else 1 / den[j]
            p[te] = pad.cpu().numpy()[te]
    np.testing.assert_allclose(p.sum(1), 1)
    return p


def run(*, extension=None, include_state=False):
    d, old, now, k, age = cohort()
    n = len(k)
    r = np.arange(n)
    enemy = (now[:, :, 5] > 0) & (np.arange(10) // 5 != k[:, None] // 5)
    delay, fire, actor = events(d, k, enemy, identity=True)
    shots, hit, dealt, own = actions(d, enemy)
    u, i = np.where(enemy)
    j = k[u]
    peer = rotate(enemy)[u, i]
    assert np.array_equal(peer != i, enemy.sum(1)[u] > 1)
    wall, fog = rays(d, now, (age + 32) / 64)
    line = wall[u, i, j]
    smoke = fog[u, i, j]
    flash = now[u, i, 14] >= 0.1
    clear = line & ~smoke & ~flash
    ready = (now[:, :, 8] > 0) & (now[:, :, 9] == 0)
    aim = np.exp(-degrees(now) / 16) * ready[:, :, None]
    raw = aim[u, i, j] * line
    screen = aim[u, i, j] * clear
    reverse = aim[u, j, i] * wall[u, j, i] * ~fog[u, j, i] * (now[u, j, 14] < 0.1)
    near = np.exp(-np.linalg.norm(now[u, i, :3] - now[u, j, :3], axis=1) / 600)
    base = np.c_[
        np.ones(len(u)),
        j >= 5,
        age[u] / 6400,
        enemy.sum(1)[u],
        near,
        now[u, i, 5] / 100,
        now[u, j, 5] / 100,
        now[u, i, 7] / 5000,
        ready[u, i],
        ready[u, j],
        shots[u, i],
        own[u],
        hit[u, i],
        dealt[u, i],
        fire[1, u, i],
        line,
        clear,
        flash,
        smoke,
        reverse,
    ]
    full = np.c_[base, screen, raw]
    index = np.full(enemy.shape, -1)
    index[u, i] = np.arange(len(u))
    source = index[u, peer]
    np.testing.assert_array_equal(np.sort(source), np.arange(len(u)))

    def swap(cols):
        z = full.copy()
        z[:, cols] = full[source][:, cols]
        return z

    bank = dict(
        distance=base[:, :5],
        no_actions=np.delete(full, [10, 12, 13, 14], axis=1),
        swap_actions=swap([10, 12, 13, 14]),
        swap_damage=swap([12, 13]),
        swap_fire=swap([10, 14]),
        swap_aim=swap([20, 21]),
        base=base,
        screen=np.c_[base, screen],
        raw=np.c_[base, raw],
        both=np.c_[base, screen, raw],
        swap=np.c_[base, screen, line * aim[u, peer, j]],
    )
    flagged = np.bincount(u, weights=line & ~clear, minlength=n) > 0
    series = d.series.to_numpy()
    ids = np.unique(series, return_inverse=True)[1]
    sample = np.random.default_rng(16).integers(ids.max() + 1, size=(3000, ids.max() + 1))
    names = d.pair.str.split("|", regex=False)
    order = np.lexsort((d.kill_tick, d.kill_row))
    rows = []
    for split, fold in [
        ("series", ids % 5),
        ("maps", np.unique(d["map"], return_inverse=True)[1]),
        ("teams", np.unique(d.pair, return_inverse=True)[1]),
    ]:
        masks = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(series, series[te])
            if split == "teams":
                blocked = set(names[te].explode())
                tr &= names.map(blocked.isdisjoint).to_numpy()
                assert blocked.isdisjoint(names[tr].explode())
            assert not np.intersect1d(series[tr], series[te]).size
            masks.append((tr, te))
        if extension is not None:
            extension(
                d,
                full,
                u,
                i,
                delay,
                actor,
                enemy,
                ids,
                sample,
                order,
                split,
                masks,
                **(dict(now=now, k=k, age=age) if include_state else {}),
            )
            continue
        for sec in (1, 5):
            event = delay <= 64 * sec
            y = np.where(event, actor, 10)
            assert enemy[r[event], y[event]].all()
            pred = {name: fit(x, u, i, y, masks) for name, x in bank.items()}
            if split == "series" and sec == 1:
                from worldteamtrade16 import joint

                np.testing.assert_allclose(pred["both"], joint(bank["both"], u, i, y, series, fold), atol=1e-4)

            def losses(p, y=y, event=event):
                total = -np.log(p[r, y])
                occur = -np.log(np.where(event, 1 - p[:, 10], p[:, 10]))
                return dict(joint=total, event=occur, identity=total - occur, brier=(1 - p[:, 10] - event) ** 2)

            losses_by_name = {key: losses(p) for key, p in pred.items()}
            for name, ref in [
                ("base", "base"),
                ("distance", "distance"),
                ("both", "distance"),
                ("no_actions", "distance"),
                ("both", "no_actions"),
                ("both", "swap_actions"),
                ("both", "swap_damage"),
                ("both", "swap_fire"),
                ("both", "swap_aim"),
                ("swap_aim", "base"),
                ("swap_damage", "base"),
                ("swap_fire", "base"),
                ("swap_actions", "base"),
                ("screen", "base"),
                ("raw", "base"),
                ("both", "screen"),
                ("both", "raw"),
                ("both", "swap"),
                ("swap", "screen"),
            ]:
                p = pred[name]
                top = p[:, :10].argmax(1)
                assert enemy[r, top].all()
                for group, mask in [("all", np.ones(n, bool)), ("flag", flagged)]:
                    choice = mask & event & (enemy.sum(1) > 1)
                    sel = order[(mask & (p[r, top] >= 0.5))[order]]
                    calls = sel[np.unique(d.kill_row.to_numpy()[sel], return_index=True)[1]]
                    hits = calls[top[calls] == y[calls]]
                    for metric, loss in losses_by_name[name].items():
                        use = choice if metric == "identity" else mask
                        diff = loss - losses_by_name[ref][metric]
                        sums = np.bincount(ids, weights=diff * use)
                        count = np.bincount(ids, weights=use)
                        lo, hi = np.quantile(sums[sample].sum(1) / count[sample].sum(1), [0.025, 0.975])
                        rows.append(
                            dict(
                                split=split,
                                seconds=sec,
                                group=group,
                                model=name,
                                ref=ref,
                                metric=metric,
                                n=use.sum(),
                                loss=loss[use].mean(),
                                delta=diff[use].mean(),
                                low=lo,
                                high=hi,
                                choices=choice.sum(),
                                correct=(top[choice] == y[choice]).sum(),
                                calls=len(calls),
                                expected=p[calls, top[calls]].sum(),
                                hits=len(hits),
                                false_calls=len(calls) - len(hits),
                                half_second=(delay[hits] >= 32).sum(),
                                median=np.median(delay[hits]) / 64 if len(hits) else -1,
                            )
                        )
            print(split, sec, flush=True)
    if extension is not None:
        return
    pd.DataFrame(rows).to_csv(OUT / "worldutilityid16_scores.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    run()
