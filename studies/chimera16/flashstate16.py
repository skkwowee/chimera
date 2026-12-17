"""Export replay flash_duration for live slots at t-0.5s and t. Not a countdown.

observed15 stores [spotted, flash_duration, is_scoped, is_defusing] after
masking dead players. Raw per-demo caches include XYZ and health first.
Do not interpret a positive report as proof the player remains blinded.
"""

import numpy as np
from history16 import DEST, OUT, development


def remaining(reports):
    """Approximate seconds left from the historical prefix ending at each frame.

    Each new positive value, including changes while positive, starts a run.
    Assume onset halfway through the preceding 0.5 s interval. Subtract
    another 0.5 s for each identical repeat, clipping at zero. A repeated
    identical flash could conceal a new onset, and overlapping effects can
    change reported duration. Initial positive runs are left censored.
    """
    last = np.zeros_like(reports[:, 0])
    age = np.zeros_like(last)
    result = []
    for frame in reports.transpose(1, 0, 2):
        age = np.where((frame > 0) & (frame == last), age + 0.5, 0.25)
        result.append(np.maximum(frame - age, 0))
        last = frame
    return np.stack(result, axis=1)


def main():
    d, h, _, _ = development()
    cached = np.load(DEST / "observed_local.npy", mmap_mode="r")
    assert cached.shape == (29258, 17, 10, 4)
    flash = cached[:, -2:, :, 1].copy()
    assert flash.shape == (len(d), 2, 10) and np.isfinite(flash).all() and flash.min() >= 0
    assert not flash[h[:, -2:, :, 5] <= 0].any()
    names = d.series.astype(str) + "/" + d.demo
    for name in names.unique():
        ix = np.flatnonzero(names == name)
        raw = np.load(DEST / "observed_local" / (name.replace("/", "_") + ".npy"), mmap_mode="r")[:, -2:]
        np.testing.assert_array_equal(raw[..., :4], h[ix, -2:][..., [0, 1, 2, 5]])
        np.testing.assert_array_equal(raw[..., 5] * (raw[..., 3] > 0), flash[ix])
    before, after = flash[:, 0], flash[:, 1]
    positive = (before > 0) & (after > 0)
    print("Demos", names.nunique(), "shape", flash.shape, "range", flash.min(), flash.max())
    print(
        "Positive by frame",
        (flash > 0).sum((0, 2)),
        "both",
        positive.sum(),
        "identical",
        (before[positive] == after[positive]).sum(),
        "decrease by half second",
        np.isclose(before[positive] - after[positive], 0.5, atol=0.001).sum(),
    )
    age = np.load(OUT / "flashlinks-local.npz")["age"]
    recent = ((age >= 0) & (age < 32)).any(1)
    eligible = recent & (h[:, -1, :, 5] > 0)
    print("Recent inferred onsets in live recipients", eligible.sum(), "positive at cut", (after[eligible] > 0).sum())
    if not (OUT / "flashstate-local.npy").exists():
        np.save(OUT / "flashstate-local.npy", flash)
    np.testing.assert_array_equal(np.load(OUT / "flashstate-local.npy"), flash)

    reports = cached[..., 1]
    estimate = remaining(reports)
    left = estimate[:, -2:].copy()
    np.testing.assert_array_equal(left[:, 0], remaining(reports[:, :-1])[:, -1])
    assert left.shape == flash.shape and ((left >= 0) & (left <= flash)).all()
    print("Estimated positive by frame", (left > 0).sum((0, 2)))
    # Persistence diagnostic only. Do not use later samples in the estimator.
    repeat = (reports[:, :-1] > 0) & (h[:, 1:, :, 5] > 0)
    identical = reports[:, 1:] == reports[:, :-1]
    for name, mask in (
        ("expired", estimate[:, :-1] == 0),
        ("short", (estimate[:, :-1] > 0) & (estimate[:, :-1] <= 0.5)),
        ("long", estimate[:, :-1] > 0.5),
    ):
        use = repeat & mask
        print(
            name,
            "live transitions",
            use.sum(),
            "same report next",
            identical[use].sum(),
            "cleared",
            (reports[:, 1:][use] == 0).sum(),
        )
    np.save(OUT / "flashleft-local.npy", left)
    np.testing.assert_array_equal(np.load(OUT / "flashleft-local.npy"), left)


if __name__ == "__main__":
    main()
