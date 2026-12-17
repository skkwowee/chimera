"""Double first-damage odds for currently linked opponents, preserving the no-hit alternative."""

import numpy as np
import pandas as pd
from cuecheck16 import devlinks
from history16 import OUT, development, load_forecasts
from social16 import peer_index

# isort: split
from firstweight15 import interval
from swing15 import weights


def main():
    dev, _, _ = load_forecasts()
    _, h, _, _ = development()
    n = len(dev)
    s = devlinks(dev)[:, -1]
    live = h[:n, -1, :, 5] > 0
    ids = np.arange(10)
    eligible = live[:, :, None] & live[:, None, :] & (ids[:, None] // 5 != ids // 5)
    assert not s[~eligible].any()
    damage = np.load(OUT / "outcomes-local.npz")["damage"][:n]
    ticks = np.where(eligible & (damage > 0), damage, 321)
    first = (ticks == ticks.min(1, keepdims=True)) & (ticks < 321)
    y = first / first.sum(1, keepdims=True).clip(min=1)
    peer = peer_index(live)
    shifted = np.take_along_axis(s, peer[:, :, None], axis=1)
    np.testing.assert_array_equal(s.sum(1), shifted.sum(1))
    rows = []
    for split in ("teams", "maps"):
        p = np.load(OUT / f"full-{split}-events.npz")["person"][..., :10].mean(0, dtype=float) * eligible
        assert p.sum(1).max() <= 1
        for group, mask in dict(
            link=s.any(1), unique=(s.sum(1) == 1) & (eligible.sum(1) > 1), unilateral=(s & ~s.transpose(0, 2, 1)).any(1)
        ).items():
            take = mask.any(1)
            frame = dev[take]
            w = weights(frame)

            def avg(x, mask=mask, take=take):
                return (x * mask).sum(1)[take] / mask.sum(1)[take]

            def score(q):
                delta = q - y
                return avg((delta**2).sum(1) + delta.sum(1) ** 2)

            old = score(p)
            for key, flag in dict(
                actual=s, rotated=shifted, shared=np.broadcast_to(s.any(1, keepdims=True), s.shape)
            ).items():
                q = p * (1 + flag) / (1 + (p * flag).sum(1, keepdims=True))
                assert q.sum(1).max() <= 1
                new = score(q)
                rows.append(
                    dict(
                        split=split,
                        sample=group,
                        recipe=key,
                        windows=len(frame),
                        targets=int(mask.sum()),
                        observed=w @ avg((y * s).sum(1)),
                        original=w @ avg((p * s).sum(1)),
                        predicted=w @ avg((q * s).sum(1)),
                        reference=w @ old,
                        brier=w @ new,
                        **interval(frame, w, old - new),
                    )
                )
    t = pd.DataFrame(rows)
    np.testing.assert_allclose(t.reference - t.brier, t.gain, atol=1e-12)
    print(t[t["sample"] == "unique"].round(6).to_string(index=False))
    t.to_csv(OUT / "spotodds.csv", index=False)


if __name__ == "__main__":
    main()
