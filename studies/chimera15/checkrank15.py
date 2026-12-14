"""Compare masking matched numbers of near and far players."""

import pandas as pd
from checkroles15 import contrasts
from compare15 import data
from context15 import compare
from history15 import blend
from rank15 import MODES
from swing15 import DEST


def main():
    compare("rank", len(MODES))
    d, y, base, valid = data()
    models = {k: blend(f"rank-17-1-1-{k}", valid, base) for k in MODES}
    models["full"] = blend("rep-17-1-1", valid, base)
    rows = [contrasts(d, y, models, "full").assign(control="full")]
    for suffix in ("", "_activity", "_route"):
        control = "near" + suffix
        pair = {k: models[k] for k in (control, "far" + suffix)}
        rows.append(contrasts(d, y, pair, control).iloc[1:].assign(control=control))
    table = pd.concat(rows, ignore_index=True)
    table.to_csv(DEST / "rank_paired.csv", index=False)
    print(
        table[["recipe", "control", "brier", "gain", "lower", "upper", "improved", "gain_outside"]]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
