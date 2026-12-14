"""Joint round, near-term and player forecasts with staged training and fold-local normalization."""

import json
import os
import time

import numpy as np
import torch
from features14 import OUT, ROOT, development, make_blocks
from torch import nn
from torch.nn import functional as F

from expand import relations, split  # isort: skip
from model import tensors  # isort: skip

STAGES = (3, 6, 10, 16)
SEEDS = (14, 114, 214)
KINDS = ("joint", "snapshot", "state", "weighted", "direction")


def inputs(d, h, r, device):
    c, x, delta, alive = tensors(d, h, device)
    rel = torch.cat([relations(chunk) for chunk in np.array_split(h, 64)]).to(device)
    route = torch.as_tensor(r, device=device)
    seq = torch.cat([x, delta, rel, route], -1)
    context = make_blocks(d, h, r)["phase"]
    return torch.cat([c, torch.tensor(context, device=device)], 1), seq, alive


def scale(c, tr):
    return c[tr].mean(0), c[tr].std(0).clamp_min(0.05)


def factor_logits(raw, coherent=False):
    # Win, ending, winner at end, swing if ongoing, direction given swing.
    win = raw[:, 0]
    yes = F.logsigmoid(raw)
    no = F.logsigmoid(-raw)
    ongoing, change = no[:, 1], no[:, 1] + yes[:, 3]
    end_ct, end_t = yes[:, 1] + no[:, 2], yes[:, 1] + yes[:, 2]
    if coherent:
        win = torch.logaddexp(end_t, ongoing + yes[:, 0]) - torch.logaddexp(end_ct, ongoing + no[:, 0])
    return torch.stack([win, change + no[:, 4], ongoing + no[:, 3], change + yes[:, 4], end_ct, end_t], 1)


def behavior_summary(player, alive):
    # Only predicted behavior reaches the team head. Never use future availability.
    p = player.sigmoid().reshape(-1, 2, 5, 5)
    mask = alive.reshape(-1, 2, 5, 1)
    mean = (p * mask).sum(2) / mask.sum(2).clamp_min(1)
    spread = ((p - mean.unsqueeze(2)).square() * mask).sum(2) / mask.sum(2).clamp_min(1)
    return torch.cat([mean.flatten(1), spread.flatten(1)], 1)


def teammate_loss(logits, labels):
    # Compare each positive action with known negatives on the same side and tick.
    p = logits.reshape(-1, 2, 5, 5)
    y = labels.reshape_as(p)
    pairs = (y.unsqueeze(3) == 1) & (y.unsqueeze(2) == 0)
    count = pairs.sum((1, 2, 3))
    penalty = F.softplus(p.unsqueeze(2) - p.unsqueeze(3))
    losses = (penalty * pairs).sum((1, 2, 3)) / count.clamp_min(1)
    return losses.sum() / (count > 0).sum().clamp_min(1)


class Joint(nn.Module):
    def __init__(self, kind, width=35, context_size=39, horizons=False):
        super().__init__()
        self.kind = kind
        self.context = nn.Sequential(
            nn.Linear(context_size, 64), nn.SiLU(), nn.Dropout(0.15), nn.Linear(64, 32), nn.SiLU()
        )
        outputs = 5 if kind in ("factor", "coherent") else 6
        self.state_logits = nn.Linear(32, outputs)
        if kind == "state":
            return
        self.embed = nn.Sequential(nn.Linear(width, 48), nn.SiLU(), nn.Linear(48, 32))
        if kind != "snapshot":
            self.memory = nn.GRU(32, 32, batch_first=True)
        self.cross = nn.MultiheadAttention(32, 4, dropout=0.1, batch_first=True)
        self.norm = nn.LayerNorm(32)
        self.player = nn.Sequential(nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 11 if horizons else 5))
        self.out = nn.Sequential(
            nn.Linear(180 if kind in ("intent", "intentPool") else 160, 64),
            nn.SiLU(),
            nn.Dropout(0.25),
            nn.Linear(64, outputs),
        )

        if kind in ("condition", "pool", "intentPool", "earlyPool"):
            self.condition = nn.Linear(32, 64)
        if kind in ("pool", "intentPool", "earlyPool"):
            self.importance = nn.Linear(32, 1)

        if kind in ("early", "earlyPool"):
            self.frame_attention = nn.MultiheadAttention(32, 4, dropout=0.1, batch_first=True)
            self.frame_norm = nn.LayerNorm(32)

    def forward(self, c, x, alive):
        state = self.context(c)
        score = self.state_logits(state)
        if self.kind == "state":
            return score, None
        if self.kind == "snapshot":
            last = x[:, -1].clone()
            last[:, :, 15:19] = 0
            z = self.embed(last)
        else:
            embeddings = self.embed(x)
            if self.kind in ("early", "earlyPool"):
                frame = embeddings.reshape(-1, 10, 32)
                invalid = x[..., 14].reshape(-1, 10) == 0
                update = self.frame_attention(frame, frame, frame, key_padding_mask=invalid, need_weights=False)[0]
                embeddings = self.frame_norm(frame + update).masked_fill(invalid[..., None], 0.0).reshape_as(embeddings)
            seq = embeddings.transpose(1, 2).reshape(-1, x.shape[1], 32)
            z = self.memory(seq)[1][-1].reshape(-1, 10, 32)
        if self.kind in ("condition", "pool", "intentPool", "earlyPool"):
            gain, bias = self.condition(state).chunk(2, -1)
            z = z * (1 + gain[:, None].tanh()) + bias[:, None]
        inter = self.cross(z, z, z, key_padding_mask=~alive, need_weights=False)[0]
        z = self.norm(z + inter)
        player = self.player(torch.cat([z, state[:, None].expand(-1, 10, -1)], -1))
        avg = (z * alive[..., None]).reshape(-1, 2, 5, 32).sum(2) / alive.reshape(-1, 2, 5).sum(
            2, keepdim=True
        ).clamp_min(1)
        maximum = z.masked_fill(~alive[..., None], -1e4).reshape(-1, 2, 5, 32).amax(2)
        if self.kind in ("pool", "intentPool", "earlyPool"):
            weight = self.importance(z).squeeze(-1).masked_fill(~alive, -torch.inf).reshape(-1, 2, 5).softmax(-1)
            avg = (weight[..., None] * z.reshape(-1, 2, 5, 32)).sum(2)
        parts = [state, avg.flatten(1), maximum.flatten(1)]
        if self.kind in ("intent", "intentPool"):
            parts.append(behavior_summary(player, alive))
        ref = self.out(torch.cat(parts, 1))
        if self.kind in ("factor", "coherent"):
            return factor_logits(score + ref, self.kind == "coherent"), player
        return score + ref, player


def masked_loss(logits, labels):
    valid = labels >= 0
    scores = F.binary_cross_entropy_with_logits(logits, labels.clamp_min(0), reduction="none")
    return (scores * valid).sum() / valid.sum().clamp_min(1)


def direction_weights(d, y, device):
    # Each eligible round gets unit mass across its ongoing swing windows.
    keys = ["series", "demo", "round"]
    mask = np.isin(y, [0, 2])
    counts = d.loc[mask].groupby(keys).series.transform("size")
    w = np.zeros(len(y), dtype=np.float32)
    w[mask] = 1 / counts.to_numpy()
    return torch.tensor(w, device=device)


def quadratic_loss(logits, win, y):
    binary = (logits[:, 0].sigmoid() - win).square()
    multi = (logits[:, 1:].softmax(1) - F.one_hot(y, 5)).square().sum(1)
    return binary, multi


def occurrence_loss(logits, y):
    # Conditional probability of a net balance change if the round continues.
    log_odds = torch.logaddexp(logits[:, 1], logits[:, 3]) - logits[:, 2]
    valid = (y >= 0) & (y < 3)
    change = ((y == 0) | (y == 2)).float()
    loss = F.binary_cross_entropy_with_logits(log_odds, change, reduction="none")
    return (loss * valid).sum() / valid.sum().clamp_min(1)


def fit(
    kind,
    seed,
    tr,
    te,
    features,
    targets,
    stages=STAGES,
    *,
    exponent=None,
    direction_weight=None,
    win_weight=1.0,
    lr=0.0015,
    decay=0.03,
    frames=None,
    aux_weight=0.35,
    rank_weight=0.0,
    action_output=None,
    horizon_weight=0.0,
    horizon_labels=None,
    quadratic=0.0,
    equal_direction=False,
    swing_weights=None,
    model_factory=Joint,
    occurrence_weight=0.0,
):
    c, x, alive = features
    if frames is not None:
        x = x[:, -frames:]
    win, y, actions, weights = targets
    if exponent is None:
        exponent = 1.0 if kind == "weighted" else 0.0
    if direction_weight is None:
        direction_weight = 0.35 if kind == "direction" else 0.0
    mean, sd = scale(c, tr)
    c = ((c - mean) / sd).clamp(-6, 6)
    torch.manual_seed(seed)
    model = model_factory(kind, x.shape[-1], c.shape[-1], horizons=bool(horizon_weight)).to(c.device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=decay)
    vals = []
    for epoch in range(1, max(stages) + 1):
        if time.time() > float(os.getenv("CHIMERA_DEADLINE", "inf")):
            raise SystemExit("cutoff")
        model.train()
        for ix in tr[torch.randperm(len(tr), device=c.device)].split(256):
            logits, aux = model(c[ix], x[ix], alive[ix])
            w = weights[ix].pow(exponent) if exponent else 1.0
            loss = F.binary_cross_entropy_with_logits(logits[:, 0], win[ix], reduction="none")
            ce = F.cross_entropy(logits[:, 1:], y[ix], reduction="none")
            if quadratic:
                bw, be = quadratic_loss(logits, win[ix], y[ix])
                loss = torch.lerp(loss, 2 * bw, quadratic)
                ce = torch.lerp(ce, 2 * be, quadratic)
            loss = ((win_weight * loss + ce) * w).mean()
            if aux is not None:
                if horizon_weight:
                    extra = horizon_labels[ix]
                    loss = loss + horizon_weight * masked_loss(aux[..., 5:], extra)
                    aux = aux[..., :5]
                lab = actions[ix]
                valid = lab >= 0
                act = F.binary_cross_entropy_with_logits(aux, lab.clamp_min(0), reduction="none")
                loss = loss + aux_weight * (act * valid).sum() / valid.sum().clamp_min(1)
                if rank_weight:
                    loss = loss + rank_weight * teammate_loss(aux, lab)
            if occurrence_weight:
                loss = loss + occurrence_weight * occurrence_loss(logits, y[ix])
            if direction_weight:
                mask = (y[ix] == 0) | (y[ix] == 2)
                direction = F.binary_cross_entropy_with_logits(
                    logits[:, 3] - logits[:, 1], (y[ix] == 2).float(), reduction="none"
                )
                if quadratic:
                    b = ((logits[:, 3] - logits[:, 1]).sigmoid() - (y[ix] == 2).float()).square()
                    direction = torch.lerp(direction, 2 * b, quadratic)
                if equal_direction:
                    sw = swing_weights[ix]
                    loss = loss + direction_weight * (sw * direction).sum() / sw.sum().clamp_min(1e-6)
                else:
                    loss = loss + direction_weight * (mask * direction).sum() / mask.sum().clamp_min(1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        if epoch in stages:
            model.eval()
            with torch.no_grad():
                res = []
                for ix in te.split(512):
                    z, behavior = model(c[ix], x[ix], alive[ix])
                    if action_output is not None and epoch == max(stages):
                        action_output.append(behavior.sigmoid().cpu().numpy())
                    res.append(torch.cat([z[:, :1].sigmoid(), z[:, 1:].softmax(1)], 1))
                vals.append(torch.cat(res).cpu().numpy())
    return np.stack(vals)


def training_targets(d, y, a, device):
    n = d.groupby(["series", "demo", "round"]).series.transform("size").to_numpy()
    return (
        torch.tensor(d.win.values, device=device, dtype=torch.float32),
        torch.tensor(y, device=device),
        torch.tensor(a, device=device, dtype=torch.float32),
        torch.tensor(16 / n, device=device, dtype=torch.float32),
    )


def main(recipes=None, folder="joint", stages=STAGES, builder=inputs, extra_labels=None):
    if recipes is None:
        recipes = {k: dict(kind=k) for k in KINDS}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    d, h, r, y = development()
    a = np.concatenate([np.load(p / "behavior.npy") for p in [ROOT, ROOT / "extra"]])
    feat = builder(d, h, r, device)
    targets = training_targets(d, y, a, device)
    extra = (
        None
        if extra_labels is None
        else torch.tensor(extra_labels(d, h, np.arange(len(d))), device=device, dtype=torch.float32)
    )
    swing = direction_weights(d, y, device) if any(cfg.get("equal_direction") for cfg in recipes.values()) else None
    dest = OUT / folder
    dest.mkdir(exist_ok=True)
    print(device, len(d), flush=True)
    for seed in SEEDS:
        for kind, config in recipes.items():
            for fold in range(8):
                path = dest / f"{kind}-{seed}-{fold}.npz"
                if path.exists():
                    continue
                tr, te = [torch.tensor(v, device=device) for v in split(d, fold)]
                start = time.time()
                p = fit(
                    seed=seed,
                    tr=tr,
                    te=te,
                    features=feat,
                    targets=targets,
                    stages=stages,
                    horizon_labels=extra,
                    swing_weights=swing,
                    **config,
                )
                assert np.isfinite(p).all()
                np.savez(path.with_suffix(".tmp.npz"), p=p, idx=te.cpu().numpy())
                path.with_suffix(".tmp.npz").replace(path)
                print(
                    json.dumps(dict(kind=kind, seed=seed, fold=fold, elapsed=round(time.time() - start, 2))), flush=True
                )


if __name__ == "__main__":
    main()
