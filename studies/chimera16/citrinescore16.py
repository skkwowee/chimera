"""Citrine. Actor, coordination and round scores on Beryl team clocks.

Sum Brier over explicit outcomes plus a residual null, binary Brier
for friendly win. Fixed forecast intervals resample series. Positive
gain favors model. Reconstruct Beryl's full ridge baseline on the
same features. Time bins describe screen lag only, not silence.
"""

import numpy as np
import pandas as pd
from berylview16 import forecast
from citrinenet16 import MAIN, OUT, SPLITS, TEST, dense, labels, load, path
from citrinepair16 import MAIN as PAIR
from citrinepair16 import TEST as EXTRA
from citrinepair16 import path as other
from history16 import development
from rotateroute16 import bootstrap


def read(z, s, k, source=path):
    with np.load(source(s, k)) as f:
        for name in ("r", "tick", "side"):
            np.testing.assert_array_equal(z[name], f[name])
        return f["pred"]


def tasks(p):
    q = p[:, :135].reshape(-1, 5, 3, 3, 3)
    return dict(
        screen=q.sum((2, 3, 4)),
        early=q[:, :, 0].sum((2, 3)),
        later=q[:, :, 2].sum((2, 3)),
        clock=q.sum((3, 4)).reshape(len(q), 15),
        shoot=q[:, :, :, 1:].sum((2, 3, 4)),
        hit=q[:, :, :, 2].sum((2, 3)),
        survive=q[:, :, :, 2, 0].sum(2),
        death=q[:, :, :, :, 1:].sum((2, 3, 4)),
        unanswered=q[:, :, :, :, 1].sum((2, 3)),
        trade=q[:, :, :, :, 2].sum((2, 3)),
        joint=p[:, :135],
        win=p[:, -1],
    )


def correct(z):
    code = labels(z)[0]
    return tasks(np.c_[np.eye(136)[code], z["win"]])


def scores(x, y):
    loss = {}
    for task, p in x.items():
        v = p.astype(float) - y[task]
        loss[task] = v**2 if task == "win" else (v**2).sum(1) + v.sum(1) ** 2
    return loss


def baseline(d, z):
    z["targets"] = {k: z["target_" + k] for k in ("screen", "shoot", "hit", "survive")}
    return forecast(d, z, {"full": z["form_full"].astype(float)})


def main():
    z = load()
    d = development()[0]
    y = correct(z)
    prior = baseline(d, z)
    rows = []
    for s in SPLITS:
        pool = {}
        for ix, (src, choices) in enumerate(
            [(path, MAIN + (TEST if s == "strict" else ())), (other, PAIR + (EXTRA if s == "strict" else ()))]
        ):
            for k in choices:
                name = "pair_" + k if ix else k
                pool[name] = scores(tasks(read(z, s, k, src)), y)
        for model in ("ridge", "bridge"):
            before = prior[s]["full"]
            q = {
                k: dense(z, before["chain_" + k if model == "bridge" and k != "screen" else k])
                for k in ("screen", "shoot", "hit", "survive")
            }
            pool[model] = scores(q, y)
        report = dense(z, z["cue"].any((1, 2, 3))).any(1)
        scopes = dict(all=np.ones(len(report), bool))
        if s == "strict":
            scopes.update(
                quiet=z["quiet"], silent=~report, no_history=~z["history"], moving=z["moving"], reports=report
            )
        tests = [("chain", r) for r in pool if not r.startswith("pair_") and r != "chain"]
        tests.extend([("pair_match", r) for r in pool if r.startswith("pair_") and r != "pair_match"])
        tests.extend([("pair_match", "chain"), ("pair_personal", "pair_bare")])
        for scope, mask in scopes.items():
            stat = bootstrap(d, z["r"][mask])
            for model, ref in tests:
                if scope != "all" and ref not in ("motion", "wrong", "direct", "pair_personal", "chain", "ridge"):
                    continue
                for k, v in pool[ref].items():
                    if scope != "all" and k not in ("screen", "survive", "later", "win"):
                        continue
                    a = v[mask]
                    b = pool[model][k][mask]
                    rows.append(
                        dict(
                            split=s,
                            scope=scope,
                            task=k,
                            model=model,
                            ref=ref,
                            n=len(a),
                            base=a.mean(),
                            score=b.mean(),
                            **stat(a - b),
                        )
                    )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "citrinescore.csv", index=False, float_format="%.10f")
    print(out.query("split=='strict' and scope=='all' and task=='screen'").to_string(index=False))


if __name__ == "__main__":
    main()
