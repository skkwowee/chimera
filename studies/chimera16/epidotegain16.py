"""Epidote. Compare forecasting and pricing a lasting team gain.
The suffix counts net deaths. A repeat kill elsewhere can preserve
a gain even when the first killer was traded. Report synchronized
paired series intervals on the same development clocks.
"""

import numpy as np
import pandas as pd
from epidotemargin16 import MAIN, OUT, TEST, load, path, prices
from epidotescore16 import SPLITS, bootstrap, development
from scipy.special import expit, logit


def main():
    z = load()
    d = development()[0]
    stat = bootstrap(d, z["r"])
    rows = []
    y = z["code"]
    for s in SPLITS:
        value = prices(z, s)
        buy = z["buy_" + s].astype(float)
        error = {}
        odds = {}
        for k in MAIN + (TEST if s == "strict" else ()):
            with np.load(path(s, k)) as f:
                for h in ("r", "tick", "side"):
                    np.testing.assert_array_equal(z[h], f[h])
                pred = f["pred"][:, :, :91]
            marginal = np.einsum("ij,ijk->ik", buy, pred)
            loss = (marginal - np.eye(91)[y]) ** 2
            error[k] = loss.sum(1)
            mass = pred[:, :, :90].reshape(-1, 3, 5, 18).sum(2)
            law = np.concatenate([mass, pred[:, :, 90:91]], axis=2)
            odds[k] = logit((law * value * buy[:, :, None]).sum((1, 2)).clip(1e-6, 1 - 1e-6))
        with np.load(OUT / f"epidoteblend-{s}-local.npz") as f:
            win = {k: f[k] for k in ("inferred", "shift", "tactical", "neutral")}
        for k, v in odds.items():
            win[k] = expit(logit(win["inferred"]) + 0.5 * (v - odds["ledger"]))
        win["augmented"] = expit(logit(win["neutral"]) + 0.5 * (odds["parallel"] - odds["ledger"]))
        for task, bank, model in [
            ("joint", error, "parallel"),
            ("win", {k: (v - z["win"]) ** 2 for k, v in win.items()}, "parallel"),
        ]:
            for k, a in bank.items():
                if k == model:
                    continue
                use = "augmented" if k in ("neutral", "tactical") else model
                b = bank[use]
                if k == use:
                    continue
                rows.append(
                    dict(split=s, task=task, ref=k, model=use, n=len(a), base=a.mean(), score=b.mean(), **stat(a - b))
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "epidotegain.csv", index=False, float_format="%.10f")
    print(out.query("split=='strict' and ref in ('inferred','direct','tactical')").to_string(index=False))


if __name__ == "__main__":
    main()
