"""Fit locked recipes and both historical controls on an explicit training split."""

import os
import sys
import time

import activity14
import condition14
import coordinate14
import early14
import factor14
import hazard14
import history14
import horizon14
import intent14
import joint14
import local_trees14
import numpy as np
import occurrence14
import pairnet14
import pandas as pd
import proper14
import relative14
import rhythm14
import rhythm_trees14
import roster14
import search14
import shared14
import social14
import sync_trees14
import teammate14
import topology14
import torch
import tune14
from activity_trees14 import extend
from blend14 import project
from calibrate14 import combine
from features14 import HERE, make_blocks, tensors
from group_trees14 import social_block

sys.path.insert(0, str(HERE.parent / "chimera13"))
import next_balance
import train
from expand import relations
from run import replace


def recipe(name):
    kind, epoch, seeds = name.split("-")
    assert seeds == "n3"
    for module, factory in [
        (topology14, topology14.fresh_zero if kind == "shapeZero" else topology14.fresh_inputs),
        (hazard14, pairnet14.fresh_inputs),
        (roster14, pairnet14.fresh_inputs),
        (shared14, pairnet14.fresh_inputs),
        (pairnet14, pairnet14.fresh_inputs),
        (occurrence14, pairnet14.fresh_inputs),
        (relative14, relative14.relative_inputs),
        (coordinate14, None),
        (proper14, activity14.activity_inputs),
        (rhythm14, rhythm14.rhythm_inputs),
        (horizon14, activity14.activity_inputs),
        (early14, activity14.activity_inputs),
        (teammate14, activity14.activity_inputs),
        (intent14, activity14.activity_inputs),
        (factor14, activity14.activity_inputs),
        (condition14, activity14.activity_inputs),
        (activity14, activity14.activity_inputs),
        (history14, history14.past_inputs),
        (social14, social14.social_inputs),
        (tune14, joint14.inputs),
    ]:
        if kind in module.RECIPES:
            builder = coordinate14.factory(kind) if module is coordinate14 else factory
            config = module.RECIPES[kind]
            break
    else:
        assert kind in joint14.KINDS
        module, builder, config = joint14, joint14.inputs, dict(kind=kind)
    end = int(epoch[1:])
    assert end in module.STAGES
    return builder, config, tuple(s for s in module.STAGES if s <= end)


def controls(d, h, r, device, tr, te, targets):
    win, y, actions, _ = targets
    inp = tensors(d, h, device)
    c, x, delta, alive = inp
    rel = torch.cat([relations(chunk) for chunk in np.array_split(h, 64)]).to(device)
    route = replace((c, torch.cat([x, rel], -1), delta, alive), torch.tensor(r, device=device))
    estimates = []
    for seed in train.SEEDS:
        w = train.fit("state", seed, tr, te, inp, win, actions)["win"]
        p = next_balance.fit("relational", seed, tr, te, route, y, classes=5)
        estimates.append(np.column_stack([w, p]))
        print("control", seed, flush=True)
    output = np.mean(estimates, axis=0, dtype=float)
    return {task: project(output, task) for task in search14.TASKS}


def predict(d, h, r, tr, te, train_win, train_endpoint, train_actions, specs):
    # The caller supplies only training labels. Test rows carry placeholders.
    assert d.index.equals(pd.RangeIndex(len(d)))
    for col in ["pair", "series", "event"]:
        assert set(d.iloc[tr][col]).isdisjoint(d.iloc[te][col])
    assert len(np.unique(np.concatenate([tr, te]))) == len(tr) + len(te)
    d = d.copy()
    win = np.full(len(d), -1, dtype=int)
    y = np.full(len(d), -1, dtype=int)
    actions = np.full((len(d), 10, 5), -1, dtype=np.int8)
    win[tr], y[tr], actions[tr] = train_win, train_endpoint, train_actions
    d["win"] = win
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    train_idx, test_idx = [torch.tensor(v, device=device) for v in (tr, te)]
    targets = joint14.training_targets(d, y, actions, device)
    base = controls(d, h, r, device, train_idx, test_idx, targets)
    models = sorted({name for spec in specs.values() for name in spec["neural"]})
    neural = {}
    swing = joint14.direction_weights(d, y, device)
    extra = {}
    for name in models:
        kind = name.split("-")[0]
        if recipe(name)[1].get("horizon_weight"):
            builder = roster14.labels if kind in roster14.RECIPES or kind in hazard14.RECIPES else horizon14.labels
            extra[kind] = torch.tensor(builder(d, h, tr), device=device, dtype=torch.float32)
    for builder in [
        joint14.inputs,
        social14.social_inputs,
        history14.past_inputs,
        activity14.activity_inputs,
        rhythm14.rhythm_inputs,
        relative14.relative_inputs,
        coordinate14.no_map,
        coordinate14.local_map,
        topology14.fresh_inputs,
        topology14.fresh_zero,
        pairnet14.fresh_inputs,
    ]:
        names = [name for name in models if recipe(name)[0] is builder]
        if not names:
            continue
        features = builder(d, h, r, device)
        for name in names:
            _, config, stages = recipe(name)
            pred = [
                joint14.fit(
                    seed=seed,
                    tr=train_idx,
                    te=test_idx,
                    features=features,
                    targets=targets,
                    stages=stages,
                    horizon_labels=extra.get(name.split("-")[0]),
                    swing_weights=swing,
                    **config,
                )[-1]
                for seed in joint14.SEEDS
            ]
            neural[name] = np.mean(pred, axis=0)
            print(name, flush=True)
        del features
    assert set(neural) == set(models)
    blocks = make_blocks(d, h, r)
    blocks["social"] = social_block(d, h)
    blocks["prior"] = history14.prior(d, h)
    kinds = {name.split("-")[1] for spec in specs.values() for name in spec["trees"]}
    required = {block for kind in kinds for block in search14.SETS[kind]}
    if required.intersection({"activity", "clock", "pace"}):
        extend(blocks, d, h, r)
    if "sync" in required:
        blocks["sync"] = sync_trees14.synchrony(h)
    if "rhythm" in required:
        blocks.update(rhythm_trees14.blocks(d, h))
    if "neutral" in required:
        local_trees14.extend_local(blocks, d, h, r)
    candidate = {}
    for task, spec in specs.items():
        truth = search14.target(d, y, task)
        pred = {name: project(neural[name], task) for name in spec["neural"]}
        for name in spec["trees"]:
            if time.time() > float(os.getenv("CHIMERA_DEADLINE", "inf")):
                raise SystemExit("cutoff")
            _, kind, leaves, stage = name.split("-")
            x = search14.design(blocks, kind)
            weights = search14.round_weights(d) if kind.endswith("W") else None
            pred[name] = search14.tree_fit(kind, task, x, truth, tr, te, int(leaves), [int(stage)], weights)[0]
            print(task, name, flush=True)
        candidate[task] = combine(pred, **{key: spec[key] for key in ["neural", "trees", "share", "power"]})
        for p in [candidate[task], base[task]]:
            assert len(p) == len(te) and np.isfinite(p).all() and (p >= 0).all()
            np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)
    return base, candidate
