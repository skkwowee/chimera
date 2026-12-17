"""Train noMapPool to anticipate directed cross-team damage."""

import sys
from functools import partial

import numpy as np
import torch
from history16 import DEST, OUT, development, folds, load_forecasts, windows
from social16 import peer_index
from torch import nn
from value16 import future

# isort: split
import coordinate14
import joint14
from features14 import ROOT


class Extra(nn.Module):
    def __init__(self, head, additive, spatial, recent=False):
        super().__init__()
        self.head = head
        self.additive = additive
        with torch.random.fork_rng(devices=[]):
            self.linear = nn.Linear(32, 34)
            self.geo = nn.Sequential(nn.Linear(18, 24), nn.SiLU(), nn.Linear(24, 1)) if spatial else None

            self.recent = nn.Linear(12, 1, bias=False) if recent else None
            if recent:
                nn.init.zeros_(self.recent.weight)

    def forward(self, x):
        self.players = x[..., :32]
        v = self.head[:-1](x)
        a, b, q, k = self.linear(v).split([1, 1, 16, 16], -1)
        scores = a + b.transpose(1, 2) - 3.5
        if not self.additive:
            scores = scores + q @ k.transpose(1, 2) / 4
        if self.geo is not None:
            scores = scores + self.geo(self.pairs[..., :18]).squeeze(-1)
            if self.recent is not None:
                scores = scores + self.recent(self.pairs[..., 18:]).squeeze(-1)
        return torch.cat([self.head[-1](v), scores], -1)


def factory(
    kind,
    width,
    context_size,
    horizons,
    additive,
    lookup,
    flow,
    competing,
    trace=None,
    rotation=None,
    contributions=None,
):
    assert horizons
    if lookup is None:
        model = joint14.Joint(kind, width, context_size, horizons=False)
    else:
        model = Spatial(kind, width - 1, context_size, horizons=False)
        model.lookup = lookup
    model.player = Extra(model.player, additive, lookup is not None, lookup is not None and lookup.shape[-1] == 30)
    model.rotation = rotation
    model.contributions = contributions
    model.trace = trace
    model.competing = competing
    model.flow = flow
    if flow:
        with torch.random.fork_rng(devices=[]):
            model.send = nn.Linear(32, 16)
            model.receive = nn.Linear(32, 16)
            model.value = nn.Linear(16, 1, bias=False)
            nn.init.zeros_(model.value.weight)
    return model


def outcomes(d, h, first=False):
    nxt = future(windows(d, h)[0])[5]
    links = np.load(DEST / "contact_local.npy", mmap_mode="r")
    live = h[:, -1, :, 5] > 0
    y = np.full((len(d), 10, 10), -1, np.float32)
    for ix in np.array_split(np.flatnonzero(nxt >= 0), 48):
        future_hits = links[nxt[ix], -10:]
        y[ix] = future_hits.any(1)
        if first:
            active = future_hits * live[ix, None, :, None]
            earliest = np.where(active, np.arange(10)[None, :, None, None], 10).min(1)
            leaders = (earliest < 10) & (earliest == earliest.min(1, keepdims=True))
            y[ix] = leaders / leaders.sum(1, keepdims=True).clip(min=1)
            np.testing.assert_allclose(y[ix].sum(1), active.any((1, 2)), atol=1e-6)
    side = np.arange(10) // 5
    valid = live[:, :, None] & live[:, None, :] & (side[:, None] != side)
    y[~valid] = -1
    assert np.array_equal(y >= 0, valid & (nxt[:, None, None] >= 0))
    return nxt, y


def geometry(h):
    blocks = []
    for t in (-1, -2, -4):
        x = h[:, t, :, :5].astype(np.float32)
        delta = x[:, None, :, :3] - x[:, :, None, :3]
        dist = np.linalg.norm(delta, axis=-1)
        yaw, pitch = np.deg2rad(x[..., 3:5]).transpose(2, 0, 1)
        look = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], -1)
        dot = (delta * look[:, :, None]).sum(-1) / dist.clip(min=1)
        blocks.extend(
            [
                np.log1p(dist / 200),
                np.abs(delta[..., 2]) / 200,
                dot,
                dot.transpose(0, 2, 1),
                np.exp(32 * (dot - 1)),
                np.exp(32 * (dot.transpose(0, 2, 1) - 1)),
            ]
        )
    z = np.stack(blocks, -1)
    assert np.isfinite(z).all()
    return z


class Spatial(joint14.Joint):
    def forward(self, c, x, alive):
        # The appended row index only retrieves past-only pair features.
        ids = x[:, -1, 0, -1].long()
        self.player.pairs = self.lookup[ids]
        logits, aux = super().forward(c, x[..., :-1], alive)
        if self.competing:
            side = torch.arange(10, device=x.device) // 5
            valid = alive[:, :, None] & alive[:, None, :] & (side[:, None] != side)
            scores = aux[..., 5:].masked_fill(~valid, -torch.inf)
            # One extra alternative per recipient represents no damage.
            joint = torch.cat([scores, torch.zeros_like(scores[:, :1])], dim=1).softmax(1)
            if self.flow or (self.trace is not None and not self.training):
                layer = self.player.recent
                correction = layer(self.player.pairs[..., 18:]).squeeze(-1)
                masked = torch.cat([scores - correction, torch.zeros_like(scores[:, :1])], 1).softmax(1)
            if self.trace is not None and not self.training:
                self.trace.append((masked[:, :-1].cpu().numpy(), layer.weight.detach().cpu().numpy()))
            edges = torch.logit(joint[:, :-1], eps=1e-7)
            aux = torch.cat([aux[..., :5], edges], -1)
        if not self.flow:
            return logits, aux
        side = torch.arange(10, device=x.device) // 5
        mask = alive[:, :, None] & alive[:, None, :] & (side[:, None] != side)
        mass = aux[..., 5:].detach().sigmoid() * mask
        if self.competing:
            mass = (joint[:, :-1] - masked[:, :-1]).detach()
            if self.flow == "peer":
                mass = mass.gather(1, self.rotation[ids, :, None].expand_as(mass))
        elif self.flow == "peer":
            # Preserve expected outgoing and incoming counts within each side.
            out = mass.sum(2, keepdim=True)
            inc = mass.sum(1, keepdim=True)
            mass = out * inc * mask / (inc * mask).sum(2, keepdim=True).clamp_min(1e-8)
        z = self.player.players.detach() if self.competing else self.player.players
        value = self.value(torch.tanh(self.send(z)[:, :, None] + self.receive(z)[:, None])).squeeze(-1)
        terms = mass * value * (1 - 2 * side[None, :, None])
        if self.contributions is not None and not self.training:
            self.contributions.append((terms.detach().cpu().numpy(), logits[:, 0].detach().cpu().numpy()))
        swing = terms.sum((1, 2))
        return torch.cat([logits[:, :1] + swing[:, None], logits[:, 1:]], 1), aux


def prior_hits(n):
    links = np.load(DEST / "contact_local.npy", mmap_mode="r")[:n, -10:]
    side = np.arange(10) // 5
    blocks = []
    for start, end in [(9, 10), (6, 9), (0, 6)]:
        dealt = links[:, start:end].any(1) & (side[:, None] != side)
        received = dealt.transpose(0, 2, 1)
        # At A,B: A hit B, B hit A, B hit another ally, another ally hit B.
        blocks.extend([dealt, received, received.sum(1, keepdims=True) > received, dealt.sum(1, keepdims=True) > dealt])
    return np.stack(blocks, -1).astype(np.float32)


def run(
    test,
    maps,
    spatial=False,
    flow=False,
    chronology=False,
    recent=False,
    first=False,
    competing=False,
    trace=False,
    centered=False,
):
    assert not (trace and centered)
    competing = competing or trace or centered
    first = first or competing
    recent = recent or first
    assert sum([flow, chronology, recent]) <= 1
    chronology = chronology or recent
    spatial = spatial or flow or chronology
    profile = "flow" if flow else ("spatial" if spatial else "edge")
    if chronology:
        profile = "recent" if recent else "chronology"
    if first:
        profile = "contest" if competing else "leader"
    if centered:
        profile = "centered"
    split = "maps" if maps else "teams"
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    device = "cpu" if test else "cuda"
    d, h, r, y = development()
    dev, _, _ = load_forecasts()
    n = len(dev)
    acts = np.concatenate([np.load(p / "behavior.npy") for p in [ROOT, ROOT / "extra"]])
    inputs = coordinate14.no_map(d.assign(win=-1), h, r, device)
    nxt, truth = outcomes(d, h, first)
    peer = peer_index(h[:, -1, :, 5] > 0)
    rotated = np.take_along_axis(truth, peer[:, None, :], axis=2)
    np.testing.assert_allclose(rotated.sum(2), truth.sum(2), atol=1e-6)
    np.testing.assert_array_equal(rotated >= 0, truth >= 0)
    modes = dict(person=truth, peer=rotated, event=truth, empty=np.full_like(truth, -1))
    result = {k: np.full((3, n), np.nan, np.float32) for k in modes}
    forecasts = {k: np.full((3, n, 10, 10), np.nan, np.float32) for k in modes}
    lookups = {}
    original = inputs
    if spatial:
        z = geometry(h)
        lookups["person"] = torch.as_tensor(z, device=device)
        lookups["peer"] = torch.as_tensor(np.take_along_axis(z, peer[:, None, :, None], axis=2), device=device)
        modes["peer"] = truth
        if flow:
            lookups["peer"] = lookups["person"]
        c, x, alive = inputs
        ids = torch.arange(len(d), device=device, dtype=x.dtype)[:, None, None, None].expand_as(x[..., :1])
        inputs = c, torch.cat([x, ids], -1), alive
        reuse = [("empty", "empty"), ("event", "person")]
        if chronology:
            # Keep the present fixed. Collapse older frames to their mean or replace both by the present.
            now, half, earlier = lookups["person"].chunk(3, -1)
            past = (half + earlier) / 2
            lookups["peer"] = torch.cat([now, past, past], -1)
            lookups["event"] = torch.cat([now, now, now], -1)
            lookups["empty"] = lookups["person"]
            reuse = [("empty", "empty"), ("person", "person")]
        if recent:
            hits = prior_hits(len(d))
            rotated_hits = np.take_along_axis(hits, peer[:, None, :, None], axis=2)
            if first:
                rotated_hits = np.take_along_axis(hits, peer[:, :, None, None], axis=1)
                np.testing.assert_array_equal(hits.sum(1), rotated_hits.sum(1))
            else:
                np.testing.assert_array_equal(hits.sum(2), rotated_hits.sum(2))
            for key, values in [("person", hits), ("peer", rotated_hits)]:
                lookups[key] = torch.cat([lookups["event"], torch.as_tensor(values, device=device)], -1)
            lookups["empty"] = lookups["person"]
            reuse = [("empty", "empty"), ("event", "event")]
        if first:
            reuse = [("empty", "empty"), ("event", "person")]
        if centered:
            lookups["peer"] = lookups["person"]
            rotation = torch.as_tensor(peer, device=device)
            terms = np.full_like(forecasts["person"], np.nan)
            intercept = np.full_like(result["person"], np.nan)
        if not test:
            for k, src in reuse:
                del modes[k]
                for suf, bank in [("parts", result), ("events", forecasts)]:
                    prior = "spatial" if flow or chronology else "edge"
                    if recent:
                        prior = "chronology"
                    if first:
                        prior = "recent"
                    if competing:
                        prior = "leader"
                    if centered:
                        prior = "contest"
                    bank[k] = np.load(OUT / f"{prior}-{split}-{suf}.npz")[src]
        elif not chronology:
            lookups["empty"] = lookups["event"] = lookups["person"]
    if trace:
        masked_probs = np.full_like(forecasts["person"], np.nan)
        coefficients = np.full((3, n, 12), np.nan, np.float32)
        if not test:
            modes = {"person": truth}
    for fold, name, tr, te in folds(d, maps):
        assert np.isin(nxt[tr], np.r_[tr, -1]).all()
        if test:
            tr, te = tr[:512], te[:64]
        train = d.assign(win=-1)
        train.loc[tr, "win"] = d.win.iloc[tr]
        labels = np.full(len(d), -1, np.int64)
        actions = np.full(acts.shape, -1, np.int8)
        labels[tr], actions[tr] = y[tr], acts[tr]
        targets = joint14.training_targets(train, labels, actions, device)
        a, b = [torch.tensor(ix.copy(), device=device) for ix in (tr, te)]
        for s, seed in enumerate(joint14.SEEDS):
            args = dict(
                seed=seed,
                tr=a,
                te=b,
                features=inputs,
                targets=targets,
                stages=(1 if test else 5,),
                **coordinate14.RECIPES["noMapPool"],
            )
            for k, v in modes.items():
                masked = np.full_like(v, -1)
                masked[tr] = v[tr]
                assert (masked[te] == -1).all()
                pred = []
                record = []
                result[k][s, te] = joint14.fit(
                    **args,
                    model_factory=partial(
                        factory,
                        competing=competing,
                        trace=record if trace and k == "person" else None,
                        additive=k == "event" and not chronology,
                        lookup=lookups.get(k),
                        rotation=rotation if centered else None,
                        contributions=record if centered and k == "person" else None,
                        flow=k if (flow or centered) and k in ("person", "peer") else None,
                    ),
                    horizon_weight=0.35,
                    horizon_labels=torch.tensor(masked, device=device),
                    action_output=pred,
                )[-1, :, 0]
                q = np.concatenate(pred)[..., 5:]
                if competing:
                    assert np.all(q.sum(1) <= 1.00001)
                forecasts[k][s, te] = q
                if centered and k == "person":
                    terms[s, te] = np.concatenate([pair[0] for pair in record])
                    intercept[s, te] = np.concatenate([pair[1] for pair in record])
                    reconstructed = intercept[s, te] + terms[s, te].sum((1, 2))
                    np.testing.assert_allclose(1 / (1 + np.exp(-reconstructed)), result[k][s, te], atol=1e-6)
                if trace and k == "person":
                    masked_probs[s, te] = np.concatenate([pair[0] for pair in record])
                    coefficients[s, te] = record[0][1]
                    assert np.isfinite(masked_probs[s, te]).all()
            if test:
                baseline = joint14.fit(**dict(args, features=original))[-1, :, 0]
                np.testing.assert_allclose(baseline, result["empty"][s, te], atol=1e-6)
                assert not np.array_equal(result["person"][s, te], baseline)
                print("Verified split isolation, label rotation, empty head and training")
                return
        print(fold, name, len(te), flush=True)
    split = "maps" if maps else "teams"
    if centered:
        np.savez(OUT / f"centered-{split}-terms-local.npz", terms=terms, intercept=intercept)
    if trace:
        assert np.isfinite(coefficients).all() and np.isfinite(masked_probs).all()
        np.savez(
            OUT / f"trace-{split}-local.npz",
            original=forecasts["person"],
            masked=masked_probs,
            weights=coefficients,
            win=result["person"],
        )
        return
    for suffix, bank in [("parts", result), ("events", forecasts)]:
        assert all(np.isfinite(v).all() for v in bank.values())
        np.savez(OUT / f"{profile}-{split}-{suffix}.npz", **bank)


if __name__ == "__main__":
    run(
        "--test" in sys.argv,
        "--maps" in sys.argv,
        "--spatial" in sys.argv,
        "--flow" in sys.argv,
        "--chronology" in sys.argv,
        "--recent" in sys.argv,
        "--leader" in sys.argv,
        "--contest" in sys.argv,
        "--trace" in sys.argv,
        "--centered" in sys.argv,
    )
