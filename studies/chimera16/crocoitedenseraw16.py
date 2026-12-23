"""Development-only 16 Hz trajectories. Exact damage-minus-one poses
are appended for auditing only. Never use the extra column as input."""

import numpy as np
import pandas as pd
from crocoiteonairraw16 import FIELDS, OFF, ROOT, DemoParser, jobs
from crocoitepreaimaudit16 import FILE as AUDIT

DIR = ROOT.parent / "crocoitedense"
GRID = np.arange(32, 129, 4)


def parts():
    with np.load(AUDIT) as f:
        s = f["s"]
        lag = np.minimum(f["give"], f["take"])
    start = 0
    for path, old, a in jobs():
        sel = np.flatnonzero((s >= start) & (s < start + len(a["r"])))
        ids, group = np.unique(s[sel], return_inverse=True)
        local = ids - start
        start += len(a["r"])
        if not len(sel):
            continue
        offset = np.broadcast_to(GRID, (len(ids), len(GRID)))
        last = np.where(lag[sel] < 999, lag[sel] - 1, 32)
        yield path, old, DIR / old.name, sel, ids, local, group, last, offset, a
    assert start > s.max()


def main():
    DIR.mkdir(exist_ok=True)
    for n, (path, old, file, sel, ids, local, group, last, offset, a) in enumerate(parts()):
        if file.exists():
            continue
        starts = a["start"][local]
        t = a["t"][local]
        ticks = t[:, None] + offset
        valid = offset <= a["remaining"][local, None]
        pre = t[group] + last
        parser = DemoParser(str(path))
        roster = parser.parse_ticks(["team_num", *FIELDS], ticks=np.unique(np.r_[starts, ticks[valid], pre]).tolist())
        roster = roster[roster.team_num.isin([2, 3])].set_index(["tick", "steamid"]).sort_index()
        assert roster.index.is_unique
        lookup = {}
        for start in np.unique(starts):
            at = roster.loc[start]
            order = [sorted(at.index[(at.team_num == side) & (at.health > 0)]) for side in (2, 3)]
            assert list(map(len, order)) == [5, 5]
            lookup[start] = order[0] + order[1]
        actors = np.asarray([lookup[start] for start in starts], np.uint64)

        def read(clock, who, roster=roster):
            index = pd.MultiIndex.from_arrays(
                [np.repeat(clock.ravel(), 10), np.broadcast_to(who, (*clock.shape, 10)).ravel()]
            )
            return roster.reindex(index)[FIELDS].fillna(0).to_numpy("f").reshape(*clock.shape, 10, -1)

        x = read(ticks, actors[:, None])
        x[~valid] = 0
        exact = read(pre, actors[group])
        with np.load(old) as f:
            np.testing.assert_array_equal(x[:, [0, 4, 8]], f["x"][local][:, np.searchsorted(OFF, [32, 48, 64])])
        tmp = file.with_suffix(".tmp.npz")
        np.savez(tmp, x=x, exact=exact, sel=sel, ids=ids, last=last)
        tmp.replace(file)
        print(n, len(ids), flush=True)


if __name__ == "__main__":
    main()
