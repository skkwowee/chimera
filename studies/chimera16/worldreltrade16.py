"""Compare responder, target and relative motion after a kill. Development only."""

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from scipy.special import expit
from worldbroad16 import OUT, compare, core, development, fit
from worldemission16 import signals
from worldpretrade16 import main as run


def main(pool=None, prefix="worldpooltrade16"):
    rows = []
    inputs = {}

    def extension(split, row, p, q, tick, after, designs, istrade, early, second, unique, total, cache, assess):
        if "signals" not in cache:
            d = development()[0]
            r = core()["r"]
            cache["signals"] = [signals(d, {"tick": tick - offset}, r) for offset in (17, 33)]
        (recent, available), (older, _) = cache["signals"]
        assert available[unique].all()
        aim = designs["one"][:, -14]
        before = designs["prior"][:, -14]
        fired = recent[row, p, 0]
        prev = cache["history"][0][:, 1:]
        fire = np.c_[cache["flash"], prev, prev * istrade[:, None], aim, before, fired, fired * aim, fired * before]
        peer = rotate(after)
        prior, one = designs["motion"]
        delta = (one[:, :, :2] - prior[:, :, :2]) / 60
        gap = one[row, q, :2] - one[row, p, :2]
        axis = gap / np.linalg.norm(gap, axis=1).clip(1)[:, None]

        def movement(vel):
            speed = np.linalg.norm(vel, axis=1)
            approach = (vel * axis).sum(1)
            across = np.abs(vel[:, 0] * axis[:, 1] - vel[:, 1] * axis[:, 0])
            return np.c_[speed, speed * aim, approach, across, approach * aim, across * aim]

        a = delta[row, p]
        b = delta[row, q]
        wrong_a = delta[row, peer[row, p]]
        wrong_b = delta[row, peer[row, q]]
        models = {
            "fire": fire,
            "move": np.c_[fire, movement(a)],
            "target": np.c_[fire, movement(-b)],
            "relative": np.c_[fire, movement(a - b)],
            "separate": np.c_[fire, movement(a), movement(-b)],
            "swapshooter": np.c_[fire, movement(wrong_a - b)],
            "swaptarget": np.c_[fire, movement(a - wrong_b)],
            "closing": np.c_[fire, movement(a - b)[:, [2, 4]]],
            "lateral": np.c_[fire, movement(a - b)[:, [3, 5]]],
        }
        inputs.update(models)
        if pool is not None:
            inputs["opponent"] = q
            for key in ["fire", "move"]:
                assess(key, models[key])
            return [("move", "fire")]
        for name, z in models.items():
            assess(name, z)
        return [("relative", k) for k in models if k != "relative"] + [("move", "fire"), ("separate", "move")]

    def matched(
        split,
        meta,
        g,
        eligible,
        w,
        fold,
        row,
        p,
        actor,
        dead,
        current,
        after,
        role,
        designs,
        delta,
        y,
        context,
        extra,
        target,
        masses,
        scores,
    ):
        n = len(g)
        ix = np.arange(n)
        post = extra[ix, 1 + dead]
        step = extra - post[:, None]
        hp = after * current[:, :, 5] / 100
        base = np.c_[context, post, delta / 128, hp[:, :5].sum(1), hp[:, 5:].sum(1), hp[ix, actor]]
        z = designs["update"][:, -16:-8]
        # Select the best aligned candidate in each pool using current state only.
        choices = []
        for sel in [p < 5, p >= 5, role[:, 0], role[:, 1]]:
            idx = np.flatnonzero(sel)
            order = idx[np.argsort(-z[idx, 2], kind="stable")]
            ids, ind = np.unique(row[order], return_index=True)
            choices.append((ids, order[ind]))
        losses = {}
        for name in ["fire", "move", "target", "relative", "separate"]:
            features = np.c_[z[:, :4], inputs[name]]
            pieces = [base]
            for ids, index in choices:
                field = np.zeros((n, features.shape[1]))
                field[ids] = features[index]
                pieces.append(field)
            x = np.column_stack(pieces)
            k = x.shape[1]

            def co(mat):
                return fit(mat, y * 0.998 + 0.001, ix, w, True, pen=30)[fold]

            direct = expit((x * co(x)).sum(1))
            beta = co(np.c_[x, step[ix, target]])
            raw = (x * beta[:, :k]).sum(1)[:, None] + np.einsum("npk,nk->np", step, beta[:, k:])
            np.testing.assert_allclose(masses[name].sum(1), 1)
            path = (expit(raw) * masses[name]).sum(1)
            losses[name + "Direct"] = ((direct - y) ** 2)[:, None]
            losses[name + "Path"] = ((path - y) ** 2)[:, None]
            losses[name + "Site"] = scores[name][:, -1:]
            losses[name + "Fixed"] = ((expit(raw) * masses["fire"]).sum(1) - y)[:, None] ** 2
        tests = [
            (k + "Path", k + t) for k in ["move", "target", "relative", "separate"] for t in ["Direct", "Site", "Fixed"]
        ] + [("relative" + t, "move" + t) for t in ["Path", "Direct"]]
        compare(rows, meta, g, eligible, 16, "matched", split, losses, tests, ["winner"])

    if pool is not None:
        return run(extension, prefix, motion=True, matched=lambda *args: pool(inputs, *args))
    run(extension, "worldreltrade16", motion=True, matched=matched)
    pd.DataFrame(rows).to_csv(OUT / "worldreltrade16_matched.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
