"""Garnet. Friendly support after a fresh, nonfatal firearm injury.

Pool decisions at injury, a quarter second later and a half second
later when the round continues with no subsequent deaths. Each
timestamp has its own risk set. No later eligibility in any input.
Pool by demo before fitting. Preserve all eligible teammates as
candidates, even those already shooting. Targets are first other
teammate to damage the same shooter within two seconds of decision,
time, personal finish or trade and helper survival through that same
deadline or earlier round end. Ties count as none. At 64 Hz the
timing bins are 1..16, 17..48 and 49..128 ticks from decision.
The exposure grid consists of hypothetical lanes off the friendly
injured player's pose. Actual opposing cell at impact supplies only
a training label and diagnostic. Never identify a shooter in advice.
"""

import numpy as np
from citrinebank16 import SPLITS, folds
from feldsparcue16 import OUT, body, build, dataset, inputs

BANK = OUT / "garnetbank-local.npz"


def load():
    with np.load(BANK) as f:
        return dict(f)


def dense(t, x):
    out = np.zeros((len(t["r"]), 5, *x.shape[1:]), x.dtype)
    out[t["g"], t["person"] % 5] = x
    return out


def prepare(data, age):
    t = build(data, age)
    f = inputs(t)
    y = t["targets"]
    clock = np.searchsorted([16, 48], t["lag"])
    end = 2 * (y["finish"].astype(int) + y["trade"]) + ~y["survive"]
    code = np.where(y["reply"], (t["answer"] % 5 * 3 + clock) * 6 + end, 90)
    assert ((code < 90) == y["reply"]).all()
    assert ((code % 6 == 4) == y["safe"]).all()
    assert ((code % 6 >= 4) == y["trade"]).all()
    assert ((code % 6 >= 2) == y["finish"]).all()
    base = f["before"][:, :-40]
    new = body(t["injured"][:, -1], t["anchor"], t["vnow"])
    team = np.c_[base, new, np.full(len(code), age / 32)]
    victim = t["injured"][:, -1]
    role = f["direct"]
    helper = t["track"][:, -1]
    pos = t["person"] % 5
    live = dense(t, np.ones(len(pos), bool))
    assert live.sum() == len(pos)
    assert not live[np.arange(len(live)), t["v"] % 5].any()
    older = body(t["track"][:, 2], t["track"][:, 1], t["old"])
    step = np.c_[t["now"][:, 2:4].sum(1) > 0, t["now"][:, :2].sum(1) > 0, helper[:, 5]]
    codebook = {k: t[k] for k in ("r", "tick", "v", "side", "win", "label", "shot", "lag", "kill", "lost", "size")}
    return dict(
        **codebook,
        age=np.full(len(code), age),
        code=code,
        live=live,
        slot=dense(t, pos),
        peer=dense(t, t["person"][t["wrong"]] % 5),
        team=team.astype("f"),
        actor=dense(t, role.astype("f")),
        prior=dense(t, older.astype("f")),
        panels=dense(t, f["hidden"].astype("f")),
        profile=f["profile"][:, :, -4:].astype("f"),
        flags=dense(t, step.astype("f")),
        injured_hp=victim[:, 5],
        fresh=y["fresh"],
        rescue=y["rescue"],
    )


def main():
    data = dataset()
    each = [prepare(data, age) for age in [0, 16, 32]]
    result = {k: np.concatenate([t[k] for t in each]) for k in each[0]}
    r = result["r"]
    result.update(folds(data[0], r))
    for s in SPLITS:
        for tr, te in zip(result["train_" + s], result["test_" + s], strict=True):
            assert not np.intersect1d(r[tr], r[te]).size
    print("total", len(r), "roles", result["live"].sum(), "classes", np.bincount(result["code"] % 6), flush=True)
    if BANK.exists():
        with np.load(BANK) as f:
            assert set(f) == set(result)
            for k, v in result.items():
                np.testing.assert_array_equal(f[k], v)
    else:
        np.savez(BANK, **result)


if __name__ == "__main__":
    main()
