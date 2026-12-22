"""Axinite. First qualifying helper per round on strict development.

Forecast at tick +38. Lead starts there and ends at each event,
with first shot separately measured. Outcomes stop at +128.
"""

import numpy as np
import pandas as pd
from axinitescore16 import OUT, load, read, tasks, truth
from camelliaview16 import first


def lists():
    b = load()
    i, j = np.where(b["live"] & b["exact"][:, None])
    z = {k: b[k][i] for k in ("r", "tick", "v", "win")}
    for k in ("shot", "lost", "hit", "finish", "trade", "quiet", "given", "damage"):
        z[k] = b[k][i, j]
    z["j"] = 5 * b["side"][i] + j
    z["seen"] = b["screen"][i, j, :].any(1)
    z["fired"] = b["history"][i, j, :, 0].any(1)
    z["step"] = b["sound"][i, j, :, 0].any((1, 2))
    z["gun"] = b["sound"][i, j, :, 1].any((1, 2))
    yaw = b["x"][i, j, :, 3]
    z["turn"] = abs((yaw[:, -1] - yaw[:, 0] + 180) % 360 - 180)
    z["hp"] = b["x"][i, j, -1, 5]

    def flatten(p):
        return {k: v[i, j] for k, v in p.items() if k not in ("win", "change")}

    pred, base = read(b, "strict", "buffer")
    p = flatten(pred)
    q = flatten(read(b, "strict", "personal")[0])
    z["instant"] = flatten(read(b, "strict", "instant")[0])
    z["onset"] = b["sound"][i, j, 0, 1].any(1)
    z["later"] = b["sound"][i, j, 1:, 1].any((1, 2))
    z["listeners"] = b["sound"][i, :, 0, 1].any(2).sum(1)
    z["material"] = base[i]
    z["context"] = pred["win"][i]
    z["advance"] = pred["change"][i, 2]
    z["decline"] = pred["change"][i, 0]
    z["net"] = (b["them"] - b["us"])[i]
    y = flatten(tasks(truth(b)))
    for k, cut in [("fire", 0.35), ("hit", 0.15), ("safe", 0.12), ("owner", 0.08), ("trade", 0.05), ("loss", 0.20)]:
        mask = z["quiet"] if k in ("hit", "owner") else z["j"] != z["v"]
        chosen = first(z["r"], z["tick"], p[k], mask & (p[k] >= cut))
        assert len(chosen) > 0
        good = y[k][chosen] > 0
        yield z, p, q, k, cut, mask, chosen, good


def main():
    rows = []
    for z, p, q, k, cut, m, idx, good in lists():
        eligible = len(np.unique(z["r"][m]))
        i = idx[good]
        event = z[dict(safe="hit", loss="lost", fire="shot", hit="hit", owner="hit", trade="finish")[k]][i]
        assert (event <= 128).all() and len(event)
        event = event - 38
        rows.append(
            dict(
                task=k,
                threshold=cut,
                eligible=eligible,
                calls=len(idx),
                coverage=len(idx) / eligible,
                hits=good.sum(),
                miss=(~good).sum(),
                expected=p[k][idx].mean(),
                personal=q[k][idx].mean(),
                instant=z["instant"][k][idx].mean(),
                observed=good.mean(),
                median=np.median(event) / 64,
                half=(event >= 32).sum(),
                second=(event >= 64).sum(),
                shot_half=((z["shot"][i] >= 70) & (z["shot"][i] <= 128)).sum(),
                won=z["win"][i].sum(),
                team_wins=z["win"][idx].sum(),
                material=z["material"][idx].mean(),
                context=z["context"][idx].mean(),
                up=z["advance"][idx].mean(),
                up_obs=(z["net"][idx] > 0).mean(),
                down=z["decline"][idx].mean(),
                down_obs=(z["net"][idx] < 0).mean(),
            )
        )
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    df.to_csv(OUT / "axinitecalls.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
