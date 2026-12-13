"""Previously permitted training maps only. Never include in reported holdouts."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from build import HERE, OUT, one, valid


def main():
    dest = OUT / "extra"
    dest.mkdir(exist_ok=True)
    source = Path.home() / ".cache/huggingface/hub/datasets--skkwowee--chimera-cs2/blobs"
    prior = [json.loads((HERE.parent / ("chimera" + s) / "series.json").read_text())["cohort"] for s in ["10", "11"]]
    hashes = {m["sha256"] for cohort in prior for r in cohort for m in r["maps"]}
    events = {r["event"] for cohort in prior for r in cohort}
    series = {r["series"] for cohort in prior for r in cohort}
    rows = []
    hist = []
    labels = []
    audit = {}
    for f in json.loads((HERE / "extra.json").read_text()):
        assert f["sha256"] not in hashes and f["series"] not in series and f["event"] not in events
        hashes.add(f["sha256"])
        p = source / f["sha256"]
        assert valid(p, f)
        name = Path(f["path"]).stem
        try:
            data, x, y, c = one(p)
        except ValueError as error:
            print("excluded", name, str(error), flush=True)
            audit[f["path"]] = {"excluded": str(error)}
            continue
        print(name, c, flush=True)
        audit[f["path"]] = c
        rows.extend([[-1, f["series"], f["event"], name, name.split("-")[-1], *r] for r in data])
        hist.append(x)
        labels.append(y)
    df = pd.DataFrame(rows, columns=["fold", "series", "event", "demo", "map", "round", "seconds", "win"])
    df.to_csv(dest / "rows.csv", index=False)
    np.save(dest / "history.npy", np.concatenate(hist))
    np.save(dest / "behavior.npy", np.concatenate(labels))
    (dest / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(len(df), df.series.nunique(), df.groupby(["series", "demo", "round"]).ngroups)


if __name__ == "__main__":
    main()
