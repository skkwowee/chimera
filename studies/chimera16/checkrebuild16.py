"""Score component replacements in the reconstructed winner pool."""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts, windows
from reliability16 import score

# isort: split
from firstweight15 import interval
from swing15 import weights


def main():
    dev, _, _ = load_forecasts()
    _, h, _, _ = development()
    _, g = windows(dev, h)
    rows = []
    for split in ["teams", "maps"]:
        parts = dict(np.load(OUT / f"rebuild-{split}-parts.npz"))
        base = np.load(OUT / f"combine-{split}-local.npz")["base"].astype(float)
        p = {"base": base}
        for k in ("now", "early", "pool", "tree"):
            p[k] = parts[k]
        for k in ("now", "person", "peer", "empty"):
            raw = (parts[k] + parts["early"] + parts["pool"] + parts["tree"]) / 4
            p["mix_" + k] = raw**0.9 / (raw**0.9 + (1 - raw) ** 0.9)
            if k == "now":
                p["raw"] = raw
        if split == "teams":
            np.testing.assert_allclose(p["mix_now"], base, atol=1e-7, rtol=0)
            print("reconstruction MAE", abs(p["mix_now"] - base).mean())
        pairs = [("base", k) for k in p if k != "base"]
        pairs.extend([(k, "mix_person") for k in ("mix_peer", "mix_empty", "mix_now")])
        np.savez(OUT / f"rebuild-{split}-local.npz", **p)
        for sample, fdata in dict(all=dev, stable=dev[g["stable"]], changed=dev[g["changed"]]).items():
            ix = fdata.index.to_numpy()
            w = weights(fdata)
            y = fdata.win.to_numpy()
            for a, b in pairs:
                old = (p[a][ix] - y) ** 2
                new = (p[b][ix] - y) ** 2
                stats = score(p[b][ix], y, w)
                rows.append(
                    dict(
                        split=split,
                        sample=sample,
                        windows=len(ix),
                        control=a,
                        recipe=b,
                        reference=w @ old,
                        brier=w @ new,
                        ece=stats["ece"],
                        auc=stats["auc"],
                        **interval(fdata, w, old - new),
                    )
                )
    table = pd.DataFrame(rows)
    assert len(table) == 72 and np.isfinite(table.select_dtypes("number")).all().all()
    np.testing.assert_allclose(table.reference - table.brier, table.gain, atol=1e-9)
    table.to_csv(OUT / "rebuild.csv", index=False)
    print(table[table["sample"] == "all"].round(7).to_string(index=False))


if __name__ == "__main__":
    main()
