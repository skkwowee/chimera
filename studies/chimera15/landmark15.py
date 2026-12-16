"""Score quiet forecasts at prospectively selectable times."""

import numpy as np
import pandas as pd
from firstcomplete15 import tick_labels
from firstweight15 import interval
from revision15 import windows
from swing15 import DEST, load_forecasts, weights


def main():
    from features14 import development

    dev, _, _ = load_forecasts()
    _, h, _, _ = development()
    prev, groups = windows(dev, h)
    quiet = groups["quiet"]
    time = dev.seconds.to_numpy()
    keys = ["series", "demo", "round"]
    earliest = dev.assign(eligible=np.where(quiet, time, np.inf)).groupby(keys).eligible.transform("min").to_numpy()
    choices = dict(balanced=quiet, first=quiet & (time == earliest))
    choices.update({str(i): quiet & (time == i) for i in range(15, 61, 5)})
    event = tick_labels(h)[0][: len(dev), 10] == 0
    rows = []
    for suffix in ("", "maps"):
        data = np.load(DEST / f"firstweight{suffix}-local-event.npz")
        complete = np.load(DEST / f"firstrefit{suffix}-local-event.npz")["full"]
        winner = np.load(DEST / f"firstexact{suffix}-moving.npy").mean(0)
        for name, mask in choices.items():
            frame = dev[mask]
            assert name == "balanced" or not frame.duplicated(keys).any()
            w = weights(frame)
            for task, truth, a, b in [
                ("prior", event, data["round"], data["prior"]),
                ("complete", event, data["round"], complete),
                ("refresh", dev.win.to_numpy(), winner[prev], winner),
            ]:
                y = truth[mask]
                old = a[mask]
                new = b[mask]
                assert old.shape == new.shape == y.shape
                loss = (old - y) ** 2
                after = (new - y) ** 2
                rows.append(
                    dict(
                        split=suffix or "teams",
                        sample=name,
                        task=task,
                        windows=len(frame),
                        observed=w @ y,
                        original=w @ old,
                        predicted=w @ new,
                        reference=w @ loss,
                        brier=w @ after,
                        **interval(frame, w, loss - after),
                    )
                )
    report = pd.DataFrame(rows)
    assert np.isfinite(report.iloc[:, 3:]).all().all()
    report.to_csv(DEST / "landmark.csv", index=False)
    print(report[report["sample"].isin(["balanced", "first", "30"])].to_string(index=False))


if __name__ == "__main__":
    main()
