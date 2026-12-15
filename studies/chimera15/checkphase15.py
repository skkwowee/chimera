"""Compare matched seeds and weighting sensitivity across five development screens."""

import sys

import numpy as np
import pandas as pd
from candidate15 import construct
from checkstagedtime15 import load, merge
from jointgain15 import CONTEXT, CURRICULUM, DENSE, FACTORS, HEALTH
from motiongain15 import motion
from sixscene15 import change, update
from swing15 import DEST, load_forecasts, weights
from transitions15 import targets

SCREENS = dict(dense=DENSE, health=HEALTH, curriculum=CURRICULUM, factorstate=FACTORS, movecontext=CONTEXT)
REPEAT = dict(dense=["shifted"], curriculum=["early"], factorstate=["mean", "halfway"])


def main(first):
    from features14 import development

    d, y, m = load_forecasts()
    frame, h, r, labels = development()
    np.testing.assert_array_equal(labels[: len(d)], y)
    t = targets(frame, h, r)[0][: len(d), :, 1]
    active = h[: len(d), -1, :, 5] > 0
    valid = y < 3
    ten = active.all(1) & (t > 0).any(1)
    assert ten.sum() == 4732 and valid[ten].all()
    w = weights(d[ten])
    original = weights(d[valid])
    kept = original[ten[valid]]
    kept = kept / kept.sum()
    base = construct(m["candidate"])["both"]

    def errors(prefix, key, block):
        q, p = merge(prefix, key) if block == "six" else load(("repeat" if block == "second" else "") + prefix, key)
        assert len(q) == (6 if block == "six" else 3)
        team = (change(update(base, q[:, :, [0, 2]].sum(2))) - (y != 1)) ** 2
        move = motion(p, active, t)[1]
        return team, move

    rows = []
    for block in ["first"] if first else ["first", "second", "six"]:
        bt, bm = errors("permutationbase", "partial", block)
        for study, keys in (SCREENS if first else REPEAT).items():
            audit = pd.read_csv(DEST / f"{study}_jointgain.csv").query("group=='ten'").set_index("recipe")
            for key in keys:
                team, move = errors(study, key, block)
                g = (bt - team)[ten]
                gm = (bm - move)[ten]
                by = pd.DataFrame({"move": w * gm, "team": w * g}).groupby(d.series.to_numpy()[ten]).sum()
                if block == "first":
                    np.testing.assert_allclose(
                        [w @ g, w @ gm], audit.loc[key, ["team_gain", "movement_gain"]].to_numpy(float), atol=1e-10
                    )
                rows.append(
                    dict(
                        block=block,
                        study=study,
                        recipe=key,
                        change=original @ team[valid],
                        overall_gain=original @ (bt - team)[valid],
                        ten_change=w @ team[ten],
                        ten_gain=w @ g,
                        original_weight_gain=kept @ g,
                        uniform_gain=g.mean(),
                        ten_move_gain=w @ gm,
                        both=(by > 0).all(axis=1).sum(),
                        leave_one_out_wins=((by.team.sum() - by.team) > 0).sum(),
                    )
                )
    table = pd.DataFrame(rows)
    assert len(table) == (19 if first else 12)
    print(table.round(6).to_string(index=False))
    print((table.select_dtypes("number") > 0).sum())
    table.to_csv(DEST / ("phase_screen.csv" if first else "phase_repeat.csv"), index=False)


if __name__ == "__main__":
    main("--first" in sys.argv)
