"""Cobaltite. Can CTs anticipate who contests the carrier group?

Train on all preplant clocks including loose C4. Use no knowledge of a
carrier or proximity to the opposing players in the friendly network.
Use public counts, clock, CT equipment, position relative to sites and
teammates, CT pulses, and potential anonymous sight, step and shot
reports. Remove the entire T side before feature scaling. Reports use
the Petalite half-second bearing estimates with same-type friendly
masking. They are noisy demo proxies and assume perfect sharing.

Learn a race over ten roles, each CT delivering or receiving the first
hit involving the carrier group. Cobaltite outcomes integrate over T
identity. All CT clocks are eligible for friendly replay. Subsets based
on a known carrier are external diagnostics only. Primary first CT
contest Brier vs no anonymous step report. Development only.
"""

import numpy as np
from cobaltitefire16 import OFF, run, sound, tensor, torch
from perovskiteear16 import Ear
from perovskiteear16 import design as reports

MAIN = ("listen", "gun", "direct")
TEST = ("step", "mute", "none", "wrong", "noeye", "stale", "alone", "fixed", "nohistory", "routes", "plain")


def design(z, b, o, k):
    # Suppress all inherited anonymous reports to isolate timing and identity.
    x, e = reports(z, b, k if k in ("fixed", "alone", "nohistory") else "mute")
    if k in ("fixed", "alone", "nohistory"):
        muted, _ = reports(z, b, "mute")
        # Use the same ablation on the team-only columns.
        if k == "fixed":
            x = muted.clone()
            x[..., 7:10] = 0
        elif k == "alone":
            x = muted
        else:
            x = muted.clone()
            x[..., -8:-1] = 0
    x = x.clone()
    x[..., 11] = 0
    fields = sound(z, b, k if k != "none" else "mute")
    if k == "none":
        fields *= 0
    # Routes are ordered by this CT's own nearer site. Undo the
    # spectator site ordering before constructing friend features.
    u = b["u"]
    row = np.arange(len(u))[:, None]
    order = z["order"][u]
    main = z["main"][u][row, order]
    alt = z["alt"][u][row, order]
    a = np.where(z["site"][u, None, None] == 0, main, alt)
    d = np.where(z["site"][u, None, None] == 0, alt, main)
    own = a[..., 3] <= d[..., 3]
    route = np.where(own[..., None], a, d)
    other = np.where(own[..., None], d, a)

    def block(v):
        now = v[..., 3]
        return np.stack(
            [
                np.exp(-now / 800),
                now < 600,
                (v[..., 0] - now).clip(-250, 250) / 250,
                (v[..., 2] - now).clip(-64, 64) / 64,
            ],
            -1,
        )

    add = np.concatenate([block(route), block(other)], -1)
    home = own.reshape(len(u), 2, 5)
    shared = home[:, :, :, None] == home[:, :, None, :]
    reports_by_ct = fields.reshape(len(u), 2, 5, -1)
    recent = reports_by_ct[..., [1, 11, 20]][:, :, None]
    reach = add.reshape(len(u), 2, 5, -1)
    advancing = np.where(shared, reach[:, :, None, :, 2], reach[:, :, None, :, 6])
    context = np.concatenate([shared[..., None], advancing[..., None], recent * advancing[..., None]], -1)
    if k == "routes":
        add *= 0
        context *= 0
    me = tensor(np.concatenate([fields, add], -1).reshape(len(u), 2, 5, -1).astype("f")) * x[..., -1:]
    peer = tensor(context.astype("f")) * e[..., -1:]
    x = torch.cat([x[..., :-1], me, x[..., -1:]], -1)
    e = torch.cat([e[..., :-1], peer, e[..., -1:]], -1)
    x[:, 0] = 0
    e[:, 0] = 0
    return x, e


class Team(Ear):
    def __init__(self, n, da, de):
        super().__init__(n, da, de)
        self.head = torch.nn.Parameter(torch.randn(n, 32, 56, device="cuda") * (0.4 / 32**0.5))
        self.bias = torch.nn.Parameter(torch.zeros(n, 1, 56, device="cuda"))
        offsets = [-3.7, -4.0, -3.3] + OFF[3:13] + [v + 0.5 for v in OFF[13:26]]
        self.offset = torch.tensor(offsets * 2 + OFF[26:30], device="cuda")

    def forward(self, x, e):
        n, b = x.shape[:2]
        f = torch.nn.functional
        raw = x[:, :, 1].reshape(n, b * 5, -1)
        h = f.silu(raw @ self.node)
        peer = (raw @ self.peer).reshape(n, b, 1, 5, 24)
        pair = (e[:, :, 1, :, :, :-1].reshape(n, b * 25, -1) @ self.pair).reshape(n, b, 5, 5, 24)
        other = (f.silu(peer + pair) * (e[:, :, 1, :, :, -1:] > 0)).sum(3).reshape(n, b * 5, 24)
        both = f.silu(torch.cat([h, other], -1) @ self.join)
        p = f.dropout(both, 0.2, self.training) @ self.head + self.offset + self.bias
        q = p.reshape(n, b, 5, 56)
        live = x[:, :, 1, :, -1:] > 0
        price = (q[..., 52:] * live).sum(2) / live.sum(2).clamp_min(1)
        return q[..., :52].masked_fill(~live, -1.0e4).reshape(n, b, 10, 26), price


if __name__ == "__main__":
    run("ear", Team, design, MAIN, TEST)
