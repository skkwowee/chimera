"""Price site pressure after projected casualties. Train on actual
losses, then integrate all ten-player outcomes from Zircon at test."""

import numpy as np
from crocoitejasperfocus16 import PRIOR, ROOT, ROUTE, compact, development, g, inputs, rotate, sample, torch
from crocoitejasperprice16 import solve, units
from crocoitezirconroster16 import BITS, MASK

FILE = ROOT / "crocoitejaspersurvive-utility-local.npz"


def features(f, z, mode):
    s = f["s"]
    x = z["x"][s, 8]
    live = f["live"]
    idx = np.arange(len(s))
    carrier = f["held"][:, :, 0]
    has = carrier.any(1)
    drop = f["drop"]
    active = has | (drop[:, 0] > 0)
    dist = f["dist"][:, 10:20, :, 0]
    site = np.where(has[:, None], dist[idx, carrier.argmax(1)], f["dist"][:, 20, :, 0]).argmin(1)
    if mode == "opposite":
        site = 1 - site
    access = dist[idx, :, site]
    clock = 115 - f["age"]
    near = np.exp(-access / 850)
    urgent = np.exp(-clock.clip(0) / 18)
    power = (0.4 + 0.6 * np.sqrt(x[:, :, 5].clip(0) / 100)) * (0.25 + 0.75 * (x[:, :, 7] / 4500).clip(0, 1))
    sign = np.where(np.arange(10) < 5, -1, 1)
    death = sign[None, :] * live
    terms = [
        death * power,
        death * near * active[:, None],
        death * near * power * active[:, None],
        carrier,
        carrier * urgent[:, None],
        death * near * urgent[:, None] * active[:, None],
    ]
    fields = np.stack(terms, 2).astype("f")
    if mode == "wrong":
        fields = fields[idx[:, None], rotate(live)]
    if mode == "base":
        fields *= 0
    if mode == "gear":
        fields[:, :, 1:] = 0
    return fields


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    with np.load(ROUTE) as f, np.load(PRIOR) as prior, np.load(MASK) as b:
        s = f["s"]
        for arr in (b, prior):
            np.testing.assert_array_equal(s, arr["s"])
        live = f["live"]
        actual = b["y"][:, :, 0]
        y = units(f["y"][:, 4])[None, :, None]
        out = dict(s=s)

        def count(taken):
            t = live[:, :5].sum(1)[:, None]
            c = live[:, 5:].sum(1)[:, None]
            left = t - taken[:, :, :5].sum(2)
            right = c - taken[:, :, 5:].sum(2)
            margin = left - right - (t - c)
            gap = np.log((left.clip(0) + 0.5) / (right.clip(0) + 0.5)) - np.log((t + 0.5) / (c + 0.5))
            extra = np.broadcast_to(taken.sum(2) >= 2, margin.shape)
            return np.stack([4 * margin, 4 * gap, 2 * (margin == 0), 2 * extra], 2), left, right

        obs = count(actual[:, None])[0][:, 0]
        delta, t, c = count(BITS[None])
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            law = prior[split + "_mask"].astype(float)
            np.testing.assert_allclose(law.sum(1), 1, atol=1e-6)
            for mode in ("base", "gear", "site", "wrong", "opposite", "small", "plain"):
                x = units(
                    np.c_[
                        f["state"],
                        compact(z, f, "compact") if mode == "small" else inputs(z, f, "still") * (mode != "plain"),
                    ]
                )
                slots = 2 * features(f, z, mode)
                loss = units(np.c_[obs, (slots * actual[:, :, None]).sum(1)])
                result = np.zeros(len(s))
                for lo in range(0, len(tr), 12):
                    sub = tr[lo : lo + 12, s]
                    idx, j = np.where(te[lo : lo + 12, s])
                    if not len(j):
                        continue
                    w = units(sub)[:, :, None]
                    mu = (w.transpose(1, 2) @ x) / w.sum(1, keepdim=True)
                    sd = (((x - mu) ** 2 * w).sum(1, keepdim=True) / w.sum(1, keepdim=True)).sqrt().clamp_min(0.025)
                    h = torch.cat([torch.ones_like(w), ((x - mu) / sd).clamp(-5, 5)], 2)
                    a = torch.cat([h, loss.expand(len(sub), -1, -1)], 2)
                    beta = solve(a, y, w, 120)[idx]
                    intercept = h[idx, j, None] @ beta[:, :-10]
                    shift = units(delta[j]) @ beta[:, -10:-6]
                    role = (units(slots[j]) @ beta[:, -6:]).transpose(1, 2) @ units(BITS.T)
                    p = (intercept + shift.transpose(1, 2) + role).sigmoid()[:, 0].cpu().numpy()
                    table = np.where((t[j] > 0) & (c[j] > 0), p, c[j] == 0)
                    result[j] = (law[j] * table).sum(1)
                out[split + "_" + mode] = result
                print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
