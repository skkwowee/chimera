"""Gentian. Competing damage risks and a shared pair intensity.

Each 32-tick interval competes ten directed hits with no contact.
A first event precludes later firsts for the same actor. In Shared
both players use the same underlying score for a particular directed
event. Their distributions can still differ due to their other risks.
The comparison with Race keeps a distinct score from each perspective.
Ready adds readiness and teammate coverage to Shared, with optional
controls. See gentiannet16 for labels. All inputs stop at the kill.

Strict exploratory variants use the Shared fit. Silent strips the
anonymous directional estimates. Timer or Mark instead offer a linear
projection of those estimates only at the actor's hazard or direction
head. They do not receive enemy identity from this projection. Other
parts of the spectator model retain full geometry. The learned inputs
of Ready use the last 16 ticks of actual teammate actions, independent
of the anonymous estimates. No feature implies awareness.
"""

import numpy as np
import torch
from gapfresh16 import rotate
from gentiannet16 import DEVICE, OUT, REV, Contact, K, V, inputs, run, tensor
from torch import nn
from torch.nn import functional as F

MAIN = ("race", "shared", "ready")
TEST = ("silent", "timer", "mark", "relay", "counter")


def path(s, key):
    return OUT / f"gentianduel-{s}-{key}-local.npz"


def make(z, key):
    x, e, *rest = inputs(z, key)
    # The last 16 columns are momentum and the prior 32 are sound.
    torch.testing.assert_close(x[..., -48:-16], tensor(z["packet"].reshape(len(x), 10, -1)))
    cur = z["past"][:, 3]
    fire = z["packets"][:, :, :, 0].any(2)
    hurt = z["packets"][:, :, :, 3].any(2)
    isgun = z["weapon"][:, 1] != ""
    ready = isgun & (cur[:, :, 8] > 0) & (cur[:, :, 9] == 0) & (cur[:, :, 14] <= 0)
    switch = z["weapon"][:, 0] != z["weapon"][:, 1]
    pace = np.linalg.norm(cur[:, :, :2] - z["past"][:, 2, :, :2], axis=2) * 8
    stable = (pace < 70) & (z["past"][:, 2, :, 5] > 0)
    g = z["geom"][:, 1]
    line = g[:, :, :, 3].astype(bool)
    old = z["geom"][:, 0, :, :, 3].astype(bool)
    live = z["live"]
    idx = np.arange(10)
    peers = (idx[:, None] // 5 == idx // 5) & (idx[:, None] != idx) & live[:, None, :]
    alt = rotate(live)
    row = np.arange(len(x))[:, None]
    if key == "counter":
        fire, hurt = (a[row, alt] for a in (fire, hurt))
    covered = (peers & line)[:, V]
    facing = line[:, K] & peers[:, V]
    watches = line.transpose(0, 2, 1)[:, K] & peers[:, V]
    curshot = covered & fire[:, None, :]
    teammate = curshot.any(2)
    cross = (facing & watches).any(2)
    new = line[:, V, K] & ~old[:, V, K]
    behind = ~line[:, K, V]
    go = ready[:, V]
    pack = np.stack(
        [
            go,
            stable[:, V],
            go & stable[:, V],
            switch[:, V],
            new,
            new & go,
            new & behind,
            fire[:, V] & line[:, V, K],
            (curshot & facing).any(2),
            teammate,
            teammate & go,
            teammate & new,
            (watches & fire[:, None, :]).any(2),
            (facing & hurt[:, None, :]).any(2),
            (watches & ready[:, None, :]).any(2),
            cross,
            cross & go,
            (covered & hurt[:, None, :]).any(2),
            facing.any(2) & behind,
        ],
        -1,
    )
    if key not in ("ready", "relay", "counter"):
        pack.fill(0)
    if key == "relay":
        pack[:, :, :8] = False
    return x, torch.cat([e, tensor(np.concatenate([pack, pack[:, REV]], 2).astype("f"))], -1), *rest


class Duel(Contact):
    def __init__(self, n, da, de, dz, key):
        super().__init__(n, da, de, dz, key)
        self.reverse = tensor(REV)
        self.report = nn.Parameter(torch.zeros(n, 32, 4, device=DEVICE))

    def forward(self, x, e, z, live, op, offset):
        n, m = live.shape[:2]
        effect = (x[..., -48:-16].flatten(1, 2) @ self.report).view(n, m, 10, 4)
        if self.key in ("silent", "timer", "mark"):
            x = x.clone()
            x[..., -48:-16] = 0
        core, h, a = self.encode(x, e, z, live, op, offset)
        raw = (h @ self.events).view(n, m, 50, 4, 2)
        if self.key != "race":
            raw = (raw + raw.index_select(2, self.reverse).flip(-1)) * 0.5
        raw = raw.masked_fill(~op[..., None, None], -1e4)
        pair = raw.view(n, m, 10, 5, 4, 2).permute(0, 1, 2, 4, 5, 3).flatten(-2)
        rates = pair.logsumexp(-1) - 4.8
        if self.key == "timer":
            rates = rates + effect
        if self.key == "mark":
            pair = pair + F.pad(effect[..., None].expand(-1, -1, -1, -1, 5), (0, 5))
        clock = self.timing(rates)
        joint = clock[..., :4, None] + pair.log_softmax(-1)
        law = torch.cat([joint.flatten(-2), clock[..., 4:]], -1)
        gun = (h @ self.lethal).view(n, m, 50, 2).masked_fill(~op[..., None], -1e4)
        gun = gun.view(n, m, 10, 5, 2).transpose(-1, -2).flatten(-2)
        lethal = F.pad(gun - 4.1, (0, 1)).log_softmax(-1)
        fate = (a @ self.fate).view(n, m, 10, 1, 5) + self.initial
        ending = (fate + self.shift * 11).log_softmax(-1)
        return law, ending, lethal, core[1], core[2]


if __name__ == "__main__":
    run(MAIN, TEST, Duel, path, make)
