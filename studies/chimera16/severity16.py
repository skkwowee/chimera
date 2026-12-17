"""Predict a recipient's elimination given each possible first damage sender."""

import sys
from functools import partial

import numpy as np
import torch
from edge16 import ROOT, Extra, Spatial, coordinate14, geometry, joint14, outcomes, prior_hits
from history16 import OUT, development, folds, load_forecasts
from second16 import Second
from second16 import targets as second_targets
from social16 import peer_index
from torch import nn
from tradehead16 import Trade
from tradehead16 import targets as trade_targets


class Severity(Spatial):
    def forward(self, c, x, alive):
        logits, aux = super().forward(c, x, alive)
        z = self.player.players
        sender = self.sender(z)[:, :, None] + self.geo(self.player.pairs)
        if self.mode == "peer":
            rotation = self.rotation[x[:, -1, 0, -1].long()]
            sender = sender.gather(1, rotation[:, :, None, None].expand_as(sender))
        if self.mode == "event" and not self.marginal:
            sender = sender * 0
        severity = self.value(torch.tanh(self.receiver(z)[:, None] + sender)).squeeze(-1)
        if self.marginal:
            if self.mode == "event":
                risk = self.direct(z)
            else:
                # Sum over possible first senders, retaining a gradient to both stages.
                marginal = (aux[..., 5:].sigmoid() * severity.sigmoid()).sum(1)
                risk = torch.logit(marginal, eps=1e-6).unsqueeze(-1)
            if self.race:
                # Compete for first elimination against the no-change alternative.
                side = torch.arange(10, device=x.device) // 5
                state = torch.cat(
                    [
                        z.detach(),
                        logits[:, :1].detach()[:, None].expand(-1, 10, -1),
                        side[None, :, None].expand(len(z), -1, -1),
                    ],
                    -1,
                )
                correction, impact, offset = self.race(state).unbind(-1)
                scores = (risk.detach().squeeze(-1) + correction).masked_fill(~alive, -torch.inf)
                prob = torch.cat([scores, torch.zeros_like(scores[:, :1])], 1).softmax(1)
                unchanged = logits[:, :1].detach() + (offset * alive).sum(1, keepdim=True) / alive.sum(1, keepdim=True)
                changed = unchanged + (2 * side - 1) * nn.functional.softplus(impact)
                chance = torch.logit(prob, eps=1e-7)
                extra = torch.stack(
                    [chance[:, :10], chance[:, 10:].expand_as(scores), changed, unchanged.expand_as(scores)], -1
                )
                if self.second:
                    response = self.second(
                        state,
                        self.player.pairs,
                        alive,
                        changed,
                        risk,
                        aux,
                        severity,
                        self.rotation[x[:, -1, 0, -1].long()],
                    )
                    extra = torch.cat([extra, response], -1)
                if self.trade:
                    response = self.trade(aux, severity, state, self.player.pairs, alive, changed)
                    extra = torch.cat([extra, response], -1)
                if self.timed:
                    # One softmax over player and half-second, plus no change.
                    cells = scores[..., None] + self.timed(state) - np.log(10)
                    joint = torch.cat([cells.flatten(1), torch.zeros_like(scores[:, :1])], 1).softmax(1)
                    times = joint[:, :100].reshape(-1, 10, 10)
                    extra = torch.cat(
                        [
                            torch.logit(times.sum(2, keepdim=True), eps=1e-7),
                            torch.logit(joint[:, 100:], eps=1e-7)[:, None].expand(-1, 10, -1),
                            extra[..., 2:],
                            torch.logit(times, eps=1e-7),
                        ],
                        -1,
                    )
                return logits, torch.cat([aux, severity, risk, extra], -1)
            if self.scenario:
                # Only training labels select the observed survival outcome.
                # At inference store both forecasts for every active player.
                side = torch.arange(10, device=x.device) // 5
                state = torch.cat(
                    [
                        z.detach(),
                        logits[:, :1].detach()[:, None].expand(-1, 10, -1),
                        side[None, :, None].expand(len(z), -1, -1),
                    ],
                    -1,
                )
                conditional = logits[:, :1].detach()[:, None] + self.scenario(state)
                return logits, torch.cat([aux, severity, risk, conditional], -1)
            return logits, torch.cat([aux, severity, risk], -1)
        return logits, torch.cat([aux, severity], -1)


def build(
    kind,
    width,
    context_size,
    horizons,
    mode,
    lookup,
    rotation,
    marginal,
    scenario=False,
    race=False,
    timed=False,
    trade=False,
    credit=False,
    second=False,
    shared=False,
):
    assert horizons
    net = Severity(kind, width - 1, context_size, horizons=False)
    net.lookup = lookup
    net.player = Extra(net.player, False, True, True)
    net.competing = True
    net.trace = net.flow = None
    net.rotation = rotation
    net.mode = mode
    net.marginal = marginal
    with torch.random.fork_rng(devices=[]):
        net.sender = nn.Linear(32, 16, bias=False)
        net.geo = nn.Linear(30, 16, bias=False)
        net.receiver = nn.Linear(32, 16)
        net.value = nn.Linear(16, 1)
        if marginal:
            net.direct = nn.Sequential(nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 1))
            nn.init.constant_(net.direct[-1].bias, -3)
        net.race = None
        if race:
            net.race = nn.Sequential(nn.Linear(34, 32), nn.SiLU(), nn.Linear(32, 3))
            nn.init.zeros_(net.race[-1].weight)
            nn.init.zeros_(net.race[-1].bias)
        net.second = Second(mode == "independent", shared) if second else None
        net.trade = Trade(mode == "independent", credit) if trade else None
        net.timed = None
        if timed:
            net.timed = nn.Sequential(nn.Linear(34, 32), nn.SiLU(), nn.Linear(32, 10))
            nn.init.zeros_(net.timed[-1].weight)
            nn.init.zeros_(net.timed[-1].bias)
        net.scenario = None
        if scenario:
            net.scenario = nn.Sequential(nn.Linear(34, 32), nn.SiLU(), nn.Linear(32, 2))
            nn.init.zeros_(net.scenario[-1].weight)
            nn.init.zeros_(net.scenario[-1].bias)
    return net


def race_targets(h, nxt, active, win, timed=False, ticks=None):
    future = h[nxt.clip(min=0), -10:, :, 5]
    when = np.where((future <= 0) & active[:, None], np.arange(10)[None, :, None], 10).min(1)
    if ticks is None:
        first = (when < 10) & (when == when.min(1, keepdims=True))
    else:
        assert not timed
        order = np.where((ticks > 0) & active, ticks, 321)
        first = (order <= 320) & (order == order.min(1, keepdims=True))
    count = first.sum(1, keepdims=True)
    out = np.full((*active.shape, 4), -1, np.float32)
    out[..., 0] = np.where(active, first / count.clip(min=1), -1)
    out[:, 0, 1] = np.where(nxt >= 0, count[:, 0] == 0, -1)
    out[..., 2] = np.where(first, win[:, None], -1)
    out[:, 0, 3] = np.where(out[:, 0, 1] == 1, win, -1)
    np.testing.assert_allclose(out[..., :2].clip(min=0).sum((1, 2)), nxt >= 0, atol=1e-6)
    if timed:
        time = np.where(active[..., None], (when[..., None] == np.arange(10)) * out[..., 0, None], -1)
        np.testing.assert_allclose(time.clip(min=0).sum(-1), out[..., 0].clip(min=0))
        out = np.concatenate([out, time], -1)
    return out


def exact_targets(h, nxt, win, full):
    labels = np.load(OUT / "outcomes-local.npz")
    ticks = labels["when"]
    damage = labels["damage"]
    live = h[:, -1, :, 5] > 0
    include = np.ones(len(h), bool) if full else nxt >= 0
    active = live & include[:, None]
    side = np.arange(10) // 5
    valid = active[:, :, None] & active[:, None, :] & (side[:, None] != side)
    order = np.where((damage > 0) & valid, damage, 321)
    lead = (order <= 320) & (order == order.min(1, keepdims=True))
    first = np.where(valid, lead / lead.sum(1, keepdims=True).clip(min=1), -1).astype(np.float32)
    dead = ticks > 0
    severity = np.where(first > 0, dead[:, None, :], -1)
    risk = np.where(active, dead, -1)
    race = race_targets(h, np.where(include, 0, -1), active, win, ticks=ticks)
    truth = np.concatenate([first, severity, risk[..., None], race], -1).astype(np.float32)
    assert (truth[~include] == -1).all()
    assert (truth[include, :, 21] >= 0).any(1).all()
    return truth


def run(
    test,
    maps,
    marginal=False,
    scenario=False,
    race=False,
    ending=False,
    timed=False,
    exact=False,
    full=False,
    trade=False,
    credit=False,
    second=False,
    shared=False,
):
    second = second or shared
    trade = trade or credit
    assert not (trade and second)
    full = full or trade or second
    exact = exact or full
    assert not (exact and (ending or timed))
    race = race or exact
    ending = ending or timed
    race = race or ending
    assert not (race and scenario)
    marginal = marginal or race
    marginal = marginal or scenario
    profile = "marginal" if marginal else "severity"
    if scenario:
        profile = "scenario"
    if race:
        profile = "race"
    if ending:
        profile = "ending"
    if timed:
        profile = "timed"
    if exact:
        profile = "full" if full else "exact"
    if trade:
        profile = "credit" if credit else "trade"
    if second:
        profile = "shared" if shared else "second"
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    device = "cpu" if test else "cuda"
    split = "maps" if maps else "teams"
    d, h, r, y = development()
    dev, _, _ = load_forecasts()
    n = len(dev)
    acts = np.concatenate([np.load(p / "behavior.npy") for p in [ROOT, ROOT / "extra"]])
    c, x, alive = coordinate14.no_map(d.assign(win=-1), h, r, device)
    ids = torch.arange(len(d), device=device, dtype=x.dtype)[:, None, None, None].expand_as(x[..., :1])
    features = c, torch.cat([x, ids], -1), alive
    now = geometry(h)[..., :6]
    lookup = torch.as_tensor(np.concatenate([now, now, now, prior_hits(len(d))], -1), device=device)
    rotation = torch.as_tensor(peer_index(h[:, -1, :, 5] > 0), device=device)
    nxt, first = outcomes(d, h, first=True)
    dead = h[nxt.clip(min=0), -1, :, 5] <= 0
    severity = np.where(first > 0, dead[:, None, :], -1).astype(np.float32)
    truth = np.concatenate([first, severity], -1)
    if marginal:
        active = (first >= 0).any(1)
        risk = np.where(active, dead, -1).astype(np.float32)
        truth = np.concatenate([truth, risk[..., None]], -1)
    if scenario:
        selected = active[..., None] & (dead[..., None] == np.arange(2))
        conditional = np.where(selected, d.win.to_numpy()[:, None, None], -1).astype(np.float32)
        assert np.array_equal((conditional >= 0).sum(-1), active)
        truth = np.concatenate([truth, conditional], -1)
    if race:
        truth = np.concatenate([truth, race_targets(h, nxt, active, d.win.to_numpy(), timed)], -1)
    assert (truth[nxt < 0] == -1).all()
    if exact:
        truth = exact_targets(h, nxt, d.win.to_numpy(), full)
    result = {k: np.full((3, n), np.nan, np.float32) for k in ["person", "peer", "event"]}
    if scenario or race:
        result = {"person": result["person"]}
    if trade:
        truth = trade_targets(truth, h[:, -1, :, 5] > 0, d.win.to_numpy(), credit)
        result["independent"] = result["person"].copy()
    if second:
        truth = second_targets(truth, h[:, -1, :, 5] > 0, d.win.to_numpy())
        result["independent"] = result["person"].copy()
    probs = {k: np.full((3, n, 10, truth.shape[-1]), np.nan, np.float32) for k in result}
    if ending:
        endpoint = np.full((3, n, 5), np.nan, np.float32)
        assert (y[nxt >= 0] < 3).all()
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
        masked = np.full_like(truth, -1)
        masked[tr] = truth[tr]
        assert (masked[te] == -1).all()
        a, b = [torch.tensor(ix.copy(), device=device) for ix in (tr, te)]
        for s, seed in enumerate(joint14.SEEDS):
            for k in result:
                pred = []
                output = joint14.fit(
                    seed=seed,
                    tr=a,
                    te=b,
                    features=features,
                    targets=targets,
                    stages=(1 if test else 5,),
                    **coordinate14.RECIPES["noMapPool"],
                    model_factory=partial(
                        build,
                        mode=k,
                        lookup=lookup,
                        rotation=rotation,
                        marginal=marginal,
                        scenario=scenario,
                        race=race,
                        timed=timed,
                        trade=trade,
                        credit=credit,
                        second=second,
                        shared=shared,
                    ),
                    horizon_weight=0.35,
                    horizon_labels=torch.as_tensor(masked, device=device),
                    action_output=pred,
                )[-1]
                result[k][s, te] = output[:, 0]
                if ending:
                    endpoint[s, te] = output[:, 1:]
                    np.testing.assert_allclose(endpoint[s, te].sum(1), 1, atol=1e-6)
                q = np.concatenate(pred)[..., 5:]
                assert np.all(q[..., :10].sum(1) <= 1.00001)
                if marginal and k != "event":
                    np.testing.assert_allclose((q[..., :10] * q[..., 10:20]).sum(1), q[..., 20], atol=2e-6)
                if timed:
                    np.testing.assert_allclose(q[..., 25:].sum(-1), q[..., 21], atol=2e-6)
                if credit:
                    np.testing.assert_allclose(q[..., 36:].sum(1), 1, atol=2e-6)
                if trade or second:
                    assert np.all(q[..., 25:35].sum(2) <= 1.00001)
                probs[k][s, te] = q
            if test:
                if scenario or race:
                    assert np.isfinite(probs["person"][s, te]).all()
                    print("Verified scenario labels, masking and marginal risk")
                    return
                if not marginal:
                    np.testing.assert_allclose(np.ptp(probs["event"][s, te, :, 10:], axis=1), 0, atol=1e-6)
                assert not np.allclose(probs["person"][s, te], probs["peer"][s, te])
                print("Verified masking, competition, recipient-only control and rotation")
                return
        print(fold, name, len(te), flush=True)
    if trade or second:
        live = h[:n, -1, :, 5] > 0
        parts = {"empty": result["person"].copy(), "event": np.load(OUT / f"full-{split}-parts.npz")["person"]}
        for key, pred in probs.items():
            r = pred[..., 21] * live
            answer = pred[..., 25:35].sum(-1)
            after = pred[..., 23] + answer * (pred[..., 35] - pred[..., 23])
            if second:
                after = pred[..., 23] + (pred[..., 25:35] * (pred[..., 35:45] - pred[..., 23, None])).sum(-1)
            base = pred[:, :, 0, 24]
            parts["peer" if key == "independent" else "person"] = base + (r * (after - base[..., None])).sum(-1)
        assert all(np.isfinite(v).all() for v in parts.values())
        np.savez(OUT / f"{profile}-{split}-parts.npz", **parts)
        np.savez(OUT / f"{profile}-{split}-events.npz", **probs)
        return
    if scenario or race:
        split = "maps" if maps else "teams"
        live = h[:n, -1, :, 5] > 0
        peer = peer_index(live)
        pred = probs["person"]
        risk = pred[..., 20]
        survive, eliminated = pred[..., 21], pred[..., 22]
        if race:
            risk = pred[..., 21] * live
            survive, eliminated = pred[..., 24], pred[..., 23]
            np.testing.assert_allclose(risk.sum(-1) + pred[:, :, 0, 22], 1, atol=2e-6)
        rotated = np.take_along_axis(risk, peer[None], axis=2)
        totals = (risk * live).reshape(3, n, 2, 5).sum(-1)
        counts = live.reshape(n, 2, 5).sum(-1)
        mean = np.repeat(totals / counts.clip(min=1), 5, axis=2)
        result["empty"] = result["person"].copy()
        for key, r in dict(person=risk, peer=rotated, event=mean).items():
            if race:
                result[key] = survive[..., 0] + (r * live * (eliminated - survive)).sum(-1)
                continue
            result[key] = ((survive + r * (eliminated - survive)) * live).sum(-1) / live.sum(-1)
        if ending:
            # Class 3 is a CT win within five seconds and class 4 is a T win.
            np.testing.assert_allclose(endpoint.sum(2), 1, atol=1e-6)
            remaining = endpoint[..., :3].sum(2)
            for key in ("person", "peer", "event"):
                result[key] = endpoint[..., 4] + remaining * result[key]
            np.save(OUT / f"{profile}-{split}-local.npy", endpoint)
        assert all(np.isfinite(v).all() for v in result.values())
        np.savez(OUT / f"{profile}-{split}-parts.npz", **result)
        np.savez(OUT / f"{profile}-{split}-events.npz", person=pred)
        return
    prior = "severity" if marginal else "contest"
    result["empty"] = np.load(OUT / f"{prior}-{split}-parts.npz")["person"]
    for suffix, bank in [("parts", result), ("events", probs)]:
        assert all(np.isfinite(v).all() for v in bank.values())
        np.savez(OUT / f"{profile}-{split}-{suffix}.npz", **bank)


if __name__ == "__main__":
    run(
        "--test" in sys.argv,
        "--maps" in sys.argv,
        "--marginal" in sys.argv,
        "--scenario" in sys.argv,
        "--race" in sys.argv,
        "--ending" in sys.argv,
        "--timed" in sys.argv,
        "--exact" in sys.argv,
        "--full" in sys.argv,
        "--trade" in sys.argv,
        "--credit" in sys.argv,
        "--second" in sys.argv,
        "--shared" in sys.argv,
    )
