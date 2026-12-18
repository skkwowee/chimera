"""Compare the same per-observer extra-target feature under nested controls, using published scores only."""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "development"


def read(name, model):
    with (ROOT / (name + ".csv")).open(newline="") as f:
        rows = [row for row in csv.DictReader(f) if row["model"] == model]
    assert len(rows) == 2 and {x["split"] for x in rows} == {"teams", "maps"}
    return {x["split"]: x for x in rows}


def main():
    clock = read("phasepatch", "clock")
    rows = []
    for name, model in [
        ("focuscount", "extra_once"),
        ("focusadjust", "once"),
        ("focushealth", "width"),
        ("focusfate", "width"),
        ("focusfate", "past"),
        ("focusfate", "current"),
    ]:
        for split, x in read(name, model).items():
            ref = clock[split]
            assert int(x["windows"]) == 1046
            gain = float(ref["brier"]) - float(x["brier"])
            assert abs(gain - float(x["gain"])) < 1e-10
            delta = float(ref["ece"]) - float(x["ece"])
            rows.append(
                dict(
                    source=name,
                    model=model,
                    split=split,
                    clock_ece=ref["ece"],
                    ece=x["ece"],
                    ece_reduction=delta,
                    brier_reduction=gain,
                    both_lower=delta > 0 and gain > 0,
                )
            )
    out = Path("outputs/chimera16/focuscal.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
