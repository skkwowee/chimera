"""Order-independent player encoder with temporal recurrence and cross-player attention."""

import numpy as np
import torch
from torch import nn

MAPS = ["ancient", "anubis", "dust2", "inferno", "mirage", "nuke", "overpass", "vertigo"]


def features(h, seconds, maps):
    assert h.ndim == 4 and h.shape[1:] == (17, 10, 14)
    live = (h[..., 5] > 0).float()
    now = h[:, -1]
    active = live[:, -1]
    score = now[:, [0, 5], 9] / 16
    teams = (
        torch.stack(
            [
                active,
                *[now[:, :, j] * active / scale for j, scale in [(5, 100), (6, 100), (7, 6000)]],
                now[:, :, 8] / 8000,
            ],
            -1,
        )
        .reshape(-1, 2, 5, 5)
        .mean(2)
    )
    diff = teams[:, 0] - teams[:, 1]
    clock = seconds.float() / 90
    obj = now[:, 0, 13]
    context = torch.cat([teams.flatten(1), diff, diff[:, 0:1] * 5, score, clock[:, None], obj[:, None], maps], 1)
    xyz = h[..., :3]
    yaw = torch.deg2rad(h[..., 3])
    side = torch.arange(10, device=h.device).ge(5).float().expand_as(live)
    base = torch.stack(
        [
            xyz[..., 0] / 2000,
            xyz[..., 1] / 2000,
            (xyz[..., 2] - 11700 * maps[:, MAPS.index("vertigo"), None, None]) / 600,
            yaw.sin(),
            yaw.cos(),
            h[..., 4] / 90,
            h[..., 5] / 100,
            h[..., 6] / 100,
            h[..., 7] / 6000,
            h[..., 8] / 8000,
            h[..., 10],
            h[..., 11],
            h[..., 12],
            side,
            live,
        ],
        -1,
    )
    delta = torch.diff(xyz, dim=1, prepend=xyz[:, :1]) / 120
    dyn = torch.cat([delta, delta.norm(dim=-1, keepdim=True)], -1).clamp(-2, 2)
    return context, base * live[..., None], dyn * live[..., None], active.bool()


class TeamModel(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        assert kind in ["state", "snapshot", "history", "multi"]
        self.state = nn.Sequential(
            nn.Linear(20 + len(MAPS), 48), nn.SiLU(), nn.Dropout(0.1), nn.Linear(48, 32), nn.SiLU()
        )
        if kind != "state":
            self.embed = nn.Sequential(nn.Linear(15 if kind == "snapshot" else 19, 32), nn.SiLU())
            if kind != "snapshot":
                self.gru = nn.GRU(32, 32, batch_first=True)
            self.attend = nn.MultiheadAttention(32, 4, batch_first=True)
            self.norm = nn.LayerNorm(32)
            self.action = nn.Sequential(nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 5))
        self.head = nn.Sequential(
            nn.Linear(32 if kind == "state" else 96, 48), nn.SiLU(), nn.Dropout(0.15), nn.Linear(48, 1)
        )

    def forward(self, c, x, delta, alive):
        s = self.state(c)
        if self.kind == "state":
            return self.head(s).squeeze(-1), None
        if self.kind == "snapshot":
            z = self.embed(x[:, -1])
        else:
            seq = self.embed(torch.cat([x, delta], -1)).transpose(1, 2).reshape(-1, 17, 32)
            z = self.gru(seq)[1][-1].reshape(-1, 10, 32)
        interaction = self.attend(z, z, z, key_padding_mask=~alive, need_weights=False)[0]
        z = self.norm(z + interaction)
        aux = self.action(torch.cat([z, s[:, None].expand(-1, 10, -1)], -1))
        pooled = (z * alive[..., None]).reshape(-1, 2, 5, 32).sum(2) / alive.reshape(-1, 2, 5).sum(
            2, keepdim=True
        ).clamp_min(1)
        return self.head(torch.cat([s, pooled.flatten(1)], 1)).squeeze(-1), aux


def tensors(rows, h, device):
    names = rows["map"].to_numpy()
    assert set(names) <= set(MAPS)
    return features(
        torch.as_tensor(h, device=device),
        torch.as_tensor(rows.seconds.values.copy(), device=device),
        torch.tensor(names[:, None] == np.array(MAPS), device=device, dtype=torch.float32),
    )
