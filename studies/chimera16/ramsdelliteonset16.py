"""Ramsdellite. Identify a new gun entering the exchange.

Keep only competitors who have not fired over the latest 48 ticks.
They can be moving, spotted or hurt, and other players can be firing.
The three endpoints are first shot anywhere by one of those players,
first gun HP on the killer by one and trade by one. Other players'
actions neither count nor censor the forecasts. Keep these players
in the scene and as possible support. All clocks carry the live
eligibility mask, even for frozen geometry. Omit training clocks
with no eligible candidate. Compare on the same clock populations.
Prefix eligibility is a demo estimate, not evidence of intention.
Development only.
"""

import time
from hashlib import sha256

import numpy as np
from ramsdellitepulse16 import augment, blocks, histories
from ramsdellitetime16 import CACHE, SEEDS, development, features, fit, groups, next_events, read, tensor, torch, truth

FILE = CACHE / "ramsdelliteonset-fresh-local.npz"
MAIN = ("onset", "frozen", "muted", "isolated", "lines")
TEST = ("extra", "previous", "swapped", "direct", "rival", "shooter")


def candidate(z):
    f = np.arange(5) + 5 * (z["killer"][:, None] < 5)
    return z["live"] & (histories(z)[0][np.arange(len(f))[:, None], f, 5] == 0)


def labels(z):
    live = candidate(z)
    events = next_events(z)
    time = np.where(live[:, None], events, 999)
    return live, time


def run():
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = read()
    d = development()[0]
    eligible, times = labels(z)
    target = truth(times)
    span = ((96 - z["age"][:, None]) / 16 - np.arange(6)).clip(0, 1)
    assert (target[:, :, :30].reshape(len(span), 3, 6, 5).sum((1, 3))[span == 0] == 0).all()
    weights = tensor(np.where(span > 0, np.log(span.clip(0.001)), -90.0).astype("f"))
    y = tensor(target)
    live = tensor(eligible)
    splits = dict(groups(d, dict(r=z["r"], frame=d.iloc[z["r"]])))
    save = {k: z[k] for k in ("r", "tick", "killer", "dt")}
    digest = sha256()
    extra = blocks(z)
    for key in MAIN + TEST:
        x = tensor(augment(z, extra, "rhythm") if key == "extra" else features(z, key))
        for s, (tr, te) in splits.items():
            if s != "strict" and key not in MAIN:
                continue
            np.testing.assert_array_equal(te.sum(0), 1)
            assert not (tr & te).any()
            a = tr & eligible.any(1)
            q = torch.stack([fit(x, live, weights, y, a, te, key, seed) for seed in SEEDS]).mean(0).cpu().numpy()
            np.testing.assert_allclose(q.sum(2), 1, atol=2e-6)
            slots = q[:, :, :30].reshape(len(span), 3, 6, 5).sum((1, 2))
            assert (slots[~eligible] < 1.0e-6).all()
            digest.update(q.tobytes())
            save[s + "_" + key] = q if key != "trade" else q[:, 2:3].copy()
            cost = ((q - target) ** 2).sum(2)
            print(
                s, key, round(time.monotonic() - start, 2), cost[(z["dt"] == 16) & eligible.any(1)].mean(0), flush=True
            )
        del x
    CACHE.mkdir(exist_ok=True, parents=True)
    np.savez(FILE, **save, digest=digest.hexdigest())
    print(digest.hexdigest(), round(time.monotonic() - start, 2))


if __name__ == "__main__":
    run()
