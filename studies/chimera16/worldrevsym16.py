"""Matched compute and readout-sign symmetry check. Development only."""

from functools import partial

import numpy as np
from worldrevmatched16 import main, prepare


def compare(out, err, split, y, branch, report, calls):
    print("max complementary errors", split, err, flush=True)
    assert err.max() < 5e-6
    pos, neg, zero, mirror, other = np.split(out, 5, axis=1)
    np.testing.assert_allclose(pos[:, :, 0] + mirror[:, :, 0], 1, atol=5e-6)
    predictions = dict(positive=pos, negative=neg, zero=zero, paired=(pos + neg) / 2, independent=(pos + other) / 2)
    names = ["direct", "aux", "integrated"]
    pairs = [
        ("paired", "independent"),
        ("paired", "positive"),
        ("paired", "negative"),
        ("paired", "zero"),
        ("positive", "negative"),
    ]
    for name, values in predictions.items():
        prob = values[:, :, 0]
        assert ((prob > 0) & (prob < 1)).all()
        for a, b in [(2, 0), (2, 1)]:
            report("winner", name + "_" + names[a], name + "_" + names[b], (prob[:, a] - y) ** 2, (prob[:, b] - y) ** 2)
        for i, head in enumerate(names):
            confidence = np.maximum(prob[:, i], 1 - prob[:, i])
            for cutoff in [0.5, 0.75]:
                sel = confidence >= cutoff
                correct = (prob[sel, i] >= 0.5) == y[sel]
                calls.append(
                    dict(
                        split=split,
                        model=name,
                        head=head,
                        cutoff=cutoff,
                        n=sel.sum(),
                        correct=correct.sum(),
                        errors=(~correct).sum(),
                        ties=(confidence[sel] == 0.5).sum(),
                        expected=confidence[sel].sum(),
                        brier=((prob[sel, i] - y[sel]) ** 2).mean(),
                        max_win_error=err[0],
                        max_event_error=err[1],
                        max_loss_error=err[2],
                    )
                )
    for a, b in pairs:
        for i, head in enumerate(names):
            left, right = predictions[a][:, i], predictions[b][:, i]
            report(head, a, b, (left[:, 0] - y) ** 2, (right[:, 0] - y) ** 2)
            if i == 2:
                target = np.eye(5)[branch]
                report("event", a, b, ((left[:, 1:] - target) ** 2).sum(1), ((right[:, 1:] - target) ** 2).sum(1))


if __name__ == "__main__":
    main(prepare=partial(prepare, symmetry=compare), quarter=True, prefix="worldrevsym16")
