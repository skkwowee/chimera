"""Group eligible teammates after an ally injury at the same pause.

One record per injury and landmark. Include every eligible helper,
regardless of any subsequent action. Reuse Zephyr's player-limited
rows. Four possible teammates, sorted by slot, with missing slots
masked. No account or enemy identifier is an input. A helper stays
eligible if they were gun-silent for 32 ticks through impact and have
yet to fire, take opposing gun HP or die since. Observed ages run
from zero through one second. Stop outcomes after two seconds from
the update or round end.

Fire is the first unique qualifying shot, with delay 1..8, 9..32,
33..64 or 65..128 ticks. A helper must fire before being hurt or dying.
Counter is the first unique helper dealing firearm damage to the
original attacker before being hurt or dying. Trade requires killing
the original attacker by any weapon strictly after that attacker killed
the ally and within two seconds of the loss. Ties for first go to the
outside state. Response prioritizes the trade if one occurs, then
counter. A distinct forecast scores counter without that priority.
End is the joint result of any eligible helper dying in the window and
the side winning the round. All labels stay out of prospective inputs.
"""

import numpy as np
from history16 import OUT
from zephyrgrid16 import FILE as GRID
from zephyrgrid16 import TASKS

FILE = OUT / "arborgrid-local.npz"


def main():
    with np.load(GRID) as f:
        z = {k: f[k] for k in ("r", "e", "age", "i", "demo", "tasks", "seen", "group")}
    with np.load(OUT / "yarnview-local.npz") as f:
        t = {k: f[k] for k in ("r", "e", "age", "i", "j", "clock", "fire", "answer", "assist_kill", "ally_live", "gap")}
    for k in ("r", "e", "age", "i"):
        np.testing.assert_array_equal(z[k], t[k])
    _, head, group, qty = np.unique(z["e"] * 128 + z["age"], return_index=True, return_inverse=True, return_counts=True)
    assert qty.max() == 4 and qty.min() == 1
    n = len(head)
    order = np.lexsort((t["i"], group))
    rank = np.arange(len(order)) - np.repeat(qty.cumsum() - qty, qty)
    ix = np.full((n, 4), -1)
    ix[group[order], rank] = order
    valid = ix >= 0
    row = np.where(valid, ix, 0)
    assert (np.diff(np.where(valid, t["i"][row], 20), axis=1)[valid[:, 1:]] > 0).all()
    for key in ("j", "clock", "ally_live", "r"):
        np.testing.assert_array_equal(t[key], t[key][head][group])
    task = dict(zip(TASKS, z["tasks"].astype(bool).T, strict=True))

    def matrix(k):
        return task[k][row] & valid

    def first(k, name):
        times = np.where(matrix(k), (t[name] - t["age"])[row], 999)
        dt = times.min(1)
        ties = ((times == dt[:, None]).sum(1) > 1) & (dt < 999)
        slot = np.where((dt == 999) | ties, 4, times.argmin(1))
        assert ((dt[slot != 4] >= 1) & (dt[slot != 4] <= 128)).all()
        print(k, "ties", ties.sum(), "events", (slot < 4).sum(), flush=True)
        return slot, dt

    who, delay = first("first", "fire")
    counter, hit = first("counter", "answer")
    trade, late = first("trade", "assist_kill")
    assert (matrix("trade").sum(1) <= 1).all()
    shot = np.where(who == 4, 16, 4 * who + np.searchsorted([8, 32, 64], delay))
    reply = np.where(trade < 4, 4 + trade, np.where(counter < 4, counter, 8))
    death = matrix("death").any(1)
    win = task["win"][head]
    np.testing.assert_array_equal(win[group], task["win"])
    out = {k: t[k][head] for k in ("e", "r", "j", "age", "clock", "ally_live")}
    seen = valid & z["seen"][row]
    out.update(
        idx=ix,
        valid=valid,
        seen=seen,
        gap=np.where(valid, t["gap"][row], 1e6),
        slot=np.where(valid, t["i"][row], -1),
        qty=qty,
        group=z["group"][head],
        demo=z["demo"][head],
        shot=shot,
        who=who,
        counter=counter,
        trade=trade,
        reply=reply,
        delay=delay,
        hit=hit,
        late=late,
        end=2 * death.astype(int) + win,
        death=matrix("death"),
        cover=matrix("cover"),
        kill=matrix("kill"),
        fire=matrix("first"),
        direct=matrix("counter"),
    )
    assert not (valid & (out["slot"] == out["j"][:, None])).any()
    print(n, np.bincount(qty), np.bincount(reply), np.bincount(shot), seen.any(1).sum(), flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
