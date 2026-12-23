"""Audit support flags at explicit lead times and separate direct replies."""

import numpy as np
import pandas as pd
from crocoiteeuclaselarchnet16 import DATA, FILE, OUT, SPLITS, load
from crocoitefeedscore16 import first


def main():
    b, z, _, _ = load()
    rows = []
    with np.load(DATA) as a, np.load(FILE) as f:
        q = a["q"]
        r = z["r"][b["s"]][q]
        t = z["t"][b["s"]][q]
        for split in SPLITS:
            for key in ("cover", "hurt", "death"):
                lag = a[dict(cover="support", hurt="incoming", death="down")[key]]
                hit = a["cover"] if key == "cover" else lag <= 128
                for model in ("full", "cue"):
                    v = f[split + "_" + key + "_" + model]
                    for cut in (0.25, 0.45, 0.65, 0.8):
                        ix = first(r, t, v >= cut, v)
                        if not len(ix):
                            continue
                        ok = ix[hit[ix]]
                        for offset in (0, 16, 32, 64):
                            later = ok[lag[ok] > offset]
                            rows.append(
                                dict(
                                    split=split,
                                    target=key,
                                    model=model,
                                    cut=cut,
                                    delay_ticks=offset,
                                    flags=len(ix),
                                    hits=len(ok),
                                    early=len(ok) - len(later),
                                    later=len(later),
                                    false=len(ix) - len(ok),
                                    later_rate=len(later) / len(ix),
                                    later_reply=a["retaliation"][later].sum(),
                                    later_incoming=(a["incoming"][later] <= 128).sum(),
                                    later_dead=(a["down"][later] <= 128).sum(),
                                )
                            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaselarchlead.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
