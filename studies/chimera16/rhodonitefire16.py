"""Rhodonite. Does modeling the next damage link improve duel survival?

All 50 possible first directed gun HP pairs, four survival states of
the participants two seconds later, plus no unique pair. First predict
time and pair jointly via competing hazards. Predict who inflicts the
next damage involving either player, including same-tick lethal hits
and no additional unique damage. Given that transition predict the
survival state. A trade is a subset of both dying. Integrate within
seed at inference. Use no true contact, survival or exposure in inputs.

Primary strict first 201-state Brier vs a single direct softmax over
those states. Plain retains the time and pair race but removes the
six-way intermediate. Matched gives the direct baseline the sequence's
total probability for each directed pair, isolating survival prediction.
All labels, fits and comparisons use development only.
"""

from hashlib import sha256

import numpy as np
import pandas as pd
from cobaltitebank16 import read as prefix
from cobaltitefire16 import (
    OUT,
    SEEDS,
    SPLIT,
    F,
    Net,
    add,
    brier,
    fit,
    load,
    record,
    setup,
    tensor,
    time,
    torch,
)
from cobaltitefire16 import design as prior
from gapfresh16 import rotate
from rhodonitebank16 import BINS, COVER, STATE, masks, read

MAIN = ("exchange", "direct", "plain")
TEST = ("bare", "wrong_cover", "back", "still", "veil", "inactive", "alone", "silent", "wrong", "stale", "flat")
OFF = (
    [-5.0, -5.0, -4.7, -4.0]
    + [0.0, 0.4, -0.25, -1.0, -1.0, -0.5]
    + [0.0, 1.0, 0.0, -0.2] * 6
    + [-5.8, -4.5, -5.8, -6.0, 1.0]
)


def path(study):
    return OUT / f"rhodonite{study}-review-local.npz"


def cover(o, k):
    possible = o["possible"]
    n = len(possible)
    with np.load(COVER) as f:
        np.testing.assert_array_equal(o["u"], f["u"])
        np.testing.assert_array_equal(possible, f["active"])
        v = np.arange(50) % 5 + 5 * (np.arange(50) < 25)
        room = f["room"][:, v]
        open_ = np.zeros_like(room)
        open_[possible] = f["walls" if k == "veil" else "seen"][:, :14]
    if k == "back":
        for a in (room, open_):
            a[..., 9:13] = a[..., [11, 12, 9, 10]]
    rev = o["reverse"]
    legal = room & possible[..., None]
    sight = open_ & legal
    safe = ~open_ & legal
    # For each target, count lines from every rival to the same endpoint.
    other = sight.reshape(n, 2, 5, 5, -1).sum(2, keepdims=True)
    all_safe = safe & (np.broadcast_to(other, (n, 2, 5, 5, 14)).reshape(n, 50, 14) == 0)
    x = []
    for group in ([1, 3], [2, 4], [5, 7], [6, 8], [9, 10], [11, 12], [13]):
        for val in (legal, sight, safe, all_safe):
            x.append(val[..., group].mean(-1))
    a = np.stack(x, -1).astype("f")
    both = np.concatenate([a, a[:, rev]], -1)
    if k == "wrong_cover":
        peer = rotate(o["live"]) % 5
        victim = peer[:, v]
        both = both[np.arange(n)[:, None], np.arange(50) // 5 * 5 + victim]
    if k == "bare":
        both *= 0
    return (both * possible[..., None]).reshape(n, 2, 5, 5, -1)


def design(z, b, o, k):
    if "kit_bank" not in z:
        z["kit_bank"] = prefix()
    np.testing.assert_array_equal(z["kit_bank"]["u"], o["u"])
    x, e = prior(z, b, z["kit_bank"], k)
    return x, torch.cat([e[..., :-1], tensor(cover(o, k)), e[..., -1:]], -1)


def target(o, friendly):
    if friendly:
        ids = np.stack([np.where(o["a"] // 5 == j, o["a"] % 5, 5 + o["v"] % 5) for j in range(2)], 1)
        hit = (ids[..., None] == np.arange(10)) & o["ok"][:, None, None]
    else:
        hit = (o["pair"][:, None, None] == np.arange(50)) & o["ok"][:, None, None]
    masks = np.column_stack(
        [
            np.searchsorted(BINS, o["first"])[:, None] == np.arange(4),
            o["step"][:, None] == np.arange(6),
            o["state"][:, None] == np.arange(4),
            o["trade"],
        ]
    )
    return hit[..., None] & masks[:, None, None, :]


class Duel(Net):
    def __init__(self, n, da, de):
        super().__init__(n, da, de)
        self.offset = torch.tensor(OFF, device="cuda")

    def forward(self, x, e):
        return super().forward(x, e).unsqueeze(2)


def branches(q):
    a = q[..., 10:34].reshape(*q.shape[:-1], 6, 4)
    if Duel.kind == "plain":
        return a[..., 0, :]
    # If already killed on the hit tick the victim cannot survive.
    instant = a[..., 0, :].clone()
    instant[..., ::2] = -1.0e4
    return torch.cat([instant.unsqueeze(-2), a[..., 1:, :]], -2)


def objective(q, y, _):
    t = q[..., :4]
    event, step, state, trade = y.split([4, 6, 4, 1], -1)
    h = event.sum(3)
    if Duel.kind == "flat":
        clock = F.pad(t.flatten(-2), (0, 1)).logsumexp(-1)
    else:
        clock = (F.pad(t, (0, 0, 0, 1)).logsumexp(3) * (1 - h.cumsum(-1) + h)).sum(-1)
    race = clock - (t * event).sum((3, 4))
    mix = q[..., 4:10]
    order = -(mix.log_softmax(-1) * step).sum((3, 4))
    if Duel.kind == "plain":
        order = 0
        fate = -(branches(q).log_softmax(-1) * state).sum((3, 4))
    else:
        fate = -(branches(q).log_softmax(-1) * state.unsqueeze(-2) * step.unsqueeze(-1)).sum((3, 4, 5))
    ret = (F.softplus(q[..., 38]) * state[..., 3] - q[..., 38] * trade[..., 0]).sum(3)
    d = q[..., 34:38]
    direct = F.pad(d.flatten(-2), (0, 1)).logsumexp(-1) - (d * state).sum((3, 4))
    loss = 0.3 * direct
    if Duel.kind != "direct":
        loss = loss + race + 0.65 * (order + fate) + 0.25 * ret
    return loss.mean((1, 2)).sum()


def decode(q):
    t = q[..., :4]
    s = t.shape[3]
    if Duel.kind == "flat":
        hit = F.pad(t.flatten(-2), (0, 1)).softmax(-1)[..., :-1].reshape_as(t)
    else:
        h = F.pad(t, (0, 0, 0, 1)).softmax(3)
        hit = h[..., :s, :] * F.pad(h[..., s:, :3].cumprod(-1), (1, 0), value=1.0)
    event = hit.sum(-1, keepdim=True)
    mode = q[..., 4:10].softmax(-1)
    p = branches(q).softmax(-1)
    if Duel.kind != "plain":
        p = (mode.unsqueeze(-1) * p).sum(-2)
    seq = event * p
    d = F.pad(q[..., 34:38].flatten(-2), (0, 1)).softmax(-1)[..., :-1].reshape_as(seq)
    return torch.cat([seq, d, event * mode, seq[..., 3:4] * q[..., 38:39].sigmoid(), hit[..., 3:] * p], -1)


def metrics(y, p):
    diff = p - y

    def score(x):
        return brier(x.reshape(*x.shape[:2], -1)).mean(1)

    state = diff.sum(2)
    result = dict(full=score(diff), pair=score(diff.sum(-1)), state=score(state), any=(state.sum(-1) ** 2).mean(1))
    for j, k in enumerate(STATE):
        result[k] = score(diff[..., j])
    for k, j in [("hitter_lives", [0, 1]), ("injured_lives", [0, 2])]:
        result[k] = score(diff[..., j].sum(-1))
    return result


def run(study, model, make, main, test):
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    _, b, u, fr, use = setup()
    z = add(load())
    o = read()
    np.testing.assert_array_equal(u, o["u"])
    friendly = study == "ear"
    label = target(o, friendly)
    y = tensor(label.astype("f"))
    truth = label[..., 10:14].astype(float)
    bank = {s: {} for s in SPLIT}
    digest = sha256()
    rows = []
    save = {}
    anchors = {}
    valid = np.concatenate([o["live"].reshape(-1, 2, 5)] * 2, 2) if friendly else o["possible"][:, None]
    assert not (label * ~valid[..., None]).any()

    def small(a):
        return np.rint(a * 65535).astype("u2")

    for k in main + test:
        Duel.kind = k
        args = (*make(z, b, o, k), y)
        for s in SPLIT if k in main else ("strict",):
            start = time.monotonic()
            split = z[s][..., u]
            assert (split[1].sum(0) == 1).all() and not (split[0] & split[1]).any()
            q = (
                torch.stack([fit(args, split, "short", seed, model, objective, decode) for seed in SEEDS])
                .mean(0)
                .cpu()
                .numpy()
            )
            assert np.isfinite(q).all() and q.min() >= 0 and q.max() < 1.00001
            digest.update(f"{s}/{k}".encode())
            digest.update(q.tobytes())
            assert not q[~valid].any()
            q = q.astype(float)
            p = q[..., 4:8] if k == "direct" else q[..., :4]
            assert p.sum((2, 3)).max() <= 1.00001
            result = metrics(truth, p)
            if k != "direct":
                assert (q[..., 15:19] <= p + 1.0e-6).all()
                assert (q[..., 14] <= p[..., 3] + 1.0e-6).all()
                result["late"] = brier((q[..., 15:19] - truth * label[..., 3:4]).reshape(len(u), p.shape[1], -1)).mean(
                    1
                )
                result["trade"] = brier(q[..., 14] - label[..., 14]).mean(1)
            bank[s][k] = result
            if k == main[0]:
                anchors[s] = p.sum(-1, keepdims=True)
                bank[s]["head"] = metrics(truth, q[..., 4:8])
            if k in ("direct", "plain"):
                match = p * (anchors[s] / p.sum(-1, keepdims=True).clip(1.0e-30))
                np.testing.assert_allclose(match.sum(-1, keepdims=True), anchors[s], atol=1.0e-6)
                bank[s]["matched_" + k] = metrics(truth, match)
            if k in main:
                if not friendly:
                    side = p.reshape(len(u), 2, 25, 4).sum(2)
                    save[s + "_" + k] = small(side)
                if s == "strict":
                    save[k] = small(p[valid])
                    if k == main[0]:
                        save["late"] = small(q[valid][..., 15:19])
                        save["step"] = small(q[valid][..., 8:15])
            print(s, k, round(time.monotonic() - start, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)
    for s, tests in bank.items():
        primary = tests.pop(main[0])
        record(rows, s, fr, masks(o, use), primary, tests)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"rhodonite{study}.csv", index=False, float_format="%.10f")
    np.savez_compressed(path(study), u=u, digest=digest.hexdigest(), **save)
    print(digest.hexdigest())
    print(df.query("scope=='first' and task=='full' and ref=='direct'").to_string(index=False))


if __name__ == "__main__":
    run("fire", Duel, design, MAIN, TEST)
