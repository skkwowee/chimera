"""Check a recipe, freeze it, then run a single comparison from the committed lock."""

import argparse
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
from features14 import HERE, OUT, ROOT, development, pair
from refit14 import joint14, predict, recipe, train
from reliability14 import reliability
from report14 import report
from search14 import SETS, STAGES, TASKS

LOCK = HERE / "final_lock.json"
CACHE = OUT / "confirmation/cache"
RESULT = OUT / "confirmation/final"
START = 1797229800
DEFAULT_END = 1797234900


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest(specs):
    assert set(specs) == set(TASKS)
    selected = {}
    for task, spec in specs.items():
        assert 0 < spec["share"] < 1 and spec["power"] > 0
        assert spec["neural"] and spec["trees"]
        for name in spec["neural"]:
            recipe(name)
        for name in spec["trees"]:
            prefix, kind, leaves, stage = name.split("-")
            assert prefix == "tree" and kind in SETS and int(leaves) in [4, 7, 15] and int(stage) in STAGES
        selected[task] = {k: spec[k] for k in ["neural", "trees", "share", "power"]}
    sources = [HERE / "confirmation.json", HERE.parent / "chimera13" / "geometry.json"]
    for study in ("chimera12", "chimera13", "chimera14"):
        sources.extend(sorted((HERE.parent / study).glob("*.py")))
    return dict(
        specs=selected,
        candidate_seeds=list(joint14.SEEDS),
        controls={
            "win": "chimera12 state",
            "endpoint": "chimera13 route",
            "direction": "chimera13 route conditioned on swing",
            "seeds": list(train.SEEDS),
        },
        bootstrap=dict(draws=20000, seed=1414),
        sources={str(p.relative_to(HERE.parent)): digest(p) for p in sources},
    )


def partition(d, held):
    expected = {
        (s["series"], s["event"], Path(f["path"]).stem)
        for s in json.loads((HERE / "confirmation.json").read_text())["cohort"]
        for f in s["maps"]
    }
    assert set(zip(held.series, held.event, held.demo, strict=True)) == expected
    assert held.pair.eq(held.demo.map(pair)).all() and held.pair.nunique() == 6
    assert held.groupby(["series", "demo", "round"]).ngroups == 354 and len(held) == 5465
    assert not held.duplicated(["series", "demo", "round", "seconds"]).any()
    assert set(d.series).isdisjoint(held.series) and set(d.event).isdisjoint(held.event)
    omitted = d.loc[d.pair.isin(held.pair), "series"].unique()
    tr = np.flatnonzero(~d.series.isin(omitted))
    assert len(tr) == 24466 and d.iloc[tr].groupby(["series", "demo"]).ngroups == 70
    return tr, np.arange(len(d), len(d) + len(held))


def check_time():
    now = time.time()
    if now < START or now >= float(os.environ.get("CHIMERA_DEADLINE", DEFAULT_END)):
        raise SystemExit("Outside the scheduled confirmation period")


def run():
    check_time()
    locked = json.loads(LOCK.read_text())
    assert locked == manifest(locked["specs"])
    root = Path.cwd()
    files = [str((HERE.parent / p).relative_to(root)) for p in locked["sources"]] + [str(LOCK.relative_to(root))]
    subprocess.run(["git", "ls-files", "--error-unmatch", *files], check=True, stdout=subprocess.DEVNULL)
    subprocess.run(["git", "diff", "--exit-code", "HEAD", "--", *files], check=True)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    RESULT.mkdir(exist_ok=False)
    (RESULT / "run.json").write_text(json.dumps(dict(commit=revision, lock=digest(LOCK)), indent=2) + "\n")
    d, h, r, y = development()
    held = pd.read_csv(CACHE / "rows.csv", usecols=lambda k: k != "win")
    tr, te = partition(d, held)
    actions = np.concatenate([np.load(folder / "behavior.npy") for folder in (ROOT, ROOT / "extra")])
    frame = pd.concat([d.drop(columns="win"), held], ignore_index=True)
    control, candidate = predict(
        frame,
        np.concatenate([h, np.load(CACHE / "history.npy")]),
        np.concatenate([r, np.load(CACHE / "routes.npy")]),
        tr,
        te,
        d.win.values[tr],
        y[tr],
        actions[tr],
        locked["specs"],
    )
    # Persist forecasts locally before reading confirmation outcomes.
    np.savez(
        RESULT / "private.npz",
        **{
            f"{label}_{task}": p
            for label, group in [("control", control), ("candidate", candidate)]
            for task, p in group.items()
        },
    )
    held["win"] = pd.read_csv(CACHE / "rows.csv", usecols=["win"]).win
    outcomes = np.load(CACHE / "labels.npy")
    tables = report(held, outcomes, control, candidate)
    tables.update(reliability(held, outcomes, control, candidate))
    for name, table in tables.items():
        table.to_csv(RESULT / f"{name}.csv", index=False)
    print(tables["summary"].to_string(index=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["check", "freeze", "run"])
    parser.add_argument("--pool", type=Path)
    args = parser.parse_args()
    if args.mode == "run":
        assert args.pool is None
        run()
        return
    assert args.pool is not None
    lock = manifest(json.loads(args.pool.read_text()))
    cols = ["series", "event", "demo", "pair", "round", "seconds"]
    tr, te = partition(pd.read_csv(OUT / "rows.csv", usecols=cols), pd.read_csv(CACHE / "rows.csv", usecols=cols))
    print("Partition and recipes verified", len(tr), len(te))
    if args.mode == "freeze":
        check_time()
        with LOCK.open("x") as f:
            json.dump(lock, f, indent=2)
            f.write("\n")
        print("Commit and push final_lock.json before running")


if __name__ == "__main__":
    main()
