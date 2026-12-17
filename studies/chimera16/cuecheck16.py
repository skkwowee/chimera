"""Check for changes of facing toward an opponent after another player's contact."""

import sys

import numpy as np
import pandas as pd
from history16 import DEST, OUT, development, load_forecasts

# isort: split
from firstweight15 import interval
from swing15 import weights


def look(x):
    yaw, pitch = np.deg2rad(x[..., 3:5]).T
    return np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], -1)


def observations(h, links):
    ids = np.arange(10)
    rows = []
    # Last five seconds only. All three measurements are inside the observed history.
    for t in range(7, 16):
        x = h[:, t]
        live = x[..., 5] > 0
        now = links[:, t] & live[:, :, None] & live[:, None, :]
        new = now & ~links[:, t - 1] & (ids[:, None] // 5 != ids // 5)
        for role, edges in enumerate((new, new.transpose(0, 2, 1))):
            i, a, b = np.where(edges & (edges.sum(2) == 1)[:, :, None])
            i, a, b = [np.repeat(v, 4) for v in (i, a, b)]
            j = a // 5 * 5 + (a + np.tile(np.arange(1, 5), len(a) // 4)) % 5
            # Exclude direct contacts in either direction for the responding teammate.
            keep = (h[i, t + 1, j, 5] > 0) & ~now[i, j, b] & ~now[i, b, j]
            i, a, b, j = [v[keep] for v in (i, a, b, j)]
            delta = x[i, :, :3] - x[i, j, None, :3]
            dist = np.linalg.norm(delta, axis=2)
            axis = delta / dist.clip(min=1)[..., None]
            direction = look(x[i, j])
            aim = (axis * direction[:, None]).sum(-1)
            r = np.arange(len(i))
            allowed = live[i] & (ids // 5 == b[:, None] // 5) & (ids != b[:, None]) & ~now[i, j, :] & ~now[i, :, j]
            cost = abs(aim - aim[r, b, None]) + 0.4 * abs(np.log((dist + 100) / (dist[r, b, None] + 100)))
            alt = np.where(allowed, cost, np.inf).argmin(1)
            valid = (
                allowed.any(1)
                & (abs(aim[r, b] - aim[r, alt]) <= 0.2)
                & (abs(np.log((dist[r, b] + 100) / (dist[r, alt] + 100))) <= 0.5)
            )
            prior = direction - look(h[i, t - 1, j])
            after = look(h[i, t + 1, j]) - direction
            diff = axis[r, b] - axis[r, alt]
            rows.append(
                pd.DataFrame(
                    dict(
                        i=i,
                        role=role,
                        t=t,
                        ally=a,
                        opponent=b,
                        other=alt,
                        responder=j,
                        range_gap=np.log((dist[r, b] + 100) / (dist[r, alt] + 100)),
                        initial=aim[r, b],
                        movement=((h[i, t + 1, j, :3] - x[i, j, :3]) * diff).sum(1),
                        same_hit=links[i, t + 1, j, b]
                        | links[i, t + 1, b, j]
                        | links[i, t + 1, j, alt]
                        | links[i, t + 1, alt, j],
                        pre=(prior * diff).sum(1),
                        post=(after * diff).sum(1),
                        aim=aim[r, b] - aim[r, alt],
                    )
                )[valid]
            )
    return pd.concat(rows, ignore_index=True)


def devlinks(dev):
    names = dev.series.astype(str) + "/" + dev.demo
    s = np.zeros((len(dev), 17, 10, 10), bool)
    for name, ix in dev.groupby(names).indices.items():
        file = OUT / "spots_cache" / (name.replace("/", "_") + ".npy")
        s[ix] = np.load(file)
    return s


def main():
    dev, _, _ = load_forecasts()
    _, h, _, _ = development()
    n = len(dev)
    spot = "--spot" in sys.argv
    if spot:
        links = devlinks(dev)
    else:
        links = np.zeros((n, 17, 10, 10), bool)
        links[:, 1:] = np.load(DEST / "contact_local.npy", mmap_mode="r")[:n] > 0
    events = observations(h[:n], links)
    rows = []
    for role, data in events.groupby("role"):
        t = data.groupby("i")[["pre", "post", "aim"]].mean()
        frame = dev.iloc[t.index]
        w = weights(frame)
        for metric, v in dict(before=t.pre, after=t.post, change=t.post - t.pre).items():
            rows.append(
                dict(
                    role="sender" if role == 0 else "recipient",
                    metric=metric,
                    pairs=len(data),
                    windows=len(t),
                    initial_gap=w @ t.aim,
                    **interval(frame, w, v.to_numpy()),
                )
            )
    out = pd.DataFrame(rows)
    assert np.isfinite(out.select_dtypes("number")).all().all()
    print(out.round(6).to_string(index=False))
    out.to_csv(OUT / ("spotcheck.csv" if spot else "cuecheck.csv"), index=False)


if __name__ == "__main__":
    main()
