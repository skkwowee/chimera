"""Development: after a hidden enemy steps, which opponent hits whom?

Latticecue16 risk set adapted to player_sound step messages. At setup
pick aligned A, then nearest hidden off-axis B with a step in ages
0..31 ticks whose latest message in that bin was within its reported
radius of the observer. Use linearly interpolated listener positions.
At the forecast 32 ticks later, require all three still alive and keep
all live opponents as possible first exchanges with the observer.
The step proxy cannot establish hearing, intent, or causal effects.
A shift requires heading within 20 degrees of B's fixed setup direction
and closer to B than A at the cutoff. Hidden_turn additionally requires
no current potential sight between the observer and B in either direction.
Geometry includes sampled map lines, flash and smoke estimates. Historical
clocks are selected by survival of the round to a pause. Anchor refers
only to forecasts from regular pauses. First uses a single earliest
eligible forecast per round, resolving clock ties by observer slot.

Predict first positive firearm HP damage involving this actor in the
next 128 ticks. Ties, other-opponent damage and no contact are misses
for B. Joint includes all 10 directional outcomes plus no unique event,
identity and direction condition on an exchange, who_b conditions on
B being that counterpart, stepper scores unconditional contact with B.
Counts from the observer's perspective: deal means the observer damages
the named opponent first, take means the observer is damaged first.
None includes ties. Calibration rows use bins labeled by lower percent
bound or one alert per round above the indicated probability threshold.

History uses current state and movement plus prior aim and sight.
Both adds forward movement and lateral ray probes from latticecue16.
Only_a and only_b require a hidden turn, with a projected static line
to just that opponent among A and B. New_a and new_b also require both
lines blocked at cutoff but permit both to open. These are geometric
possibilities, not trajectories or perception. Actual adds marked steps
and turning to both. Wrong rotates source among living teammates. Other
uses a different living listener where possible. Broad ignores radius.
Lag shifts messages one bin. Previous and peer vary the rotation. All
cue variants retain the same occurrence probability. Prior_fire marks
weapon discharges instead of steps in the same step-selected population.
All tests hold out both teams, event and map. Positive gain means lower
Brier. Pointwise series intervals condition on the fitted predictions.
"""

import latticecue16 as lattice
import numpy as np
import pandas as pd
from crestclock16 import step_bin
from focalcue16 import events
from gapfresh16 import rotate
from history16 import OUT, development
from prismcue16 import candidates, dot, face, lock, norm, unit
from rotateroute16 import bootstrap


def cohort(h, seen):
    r, k, i, a, _, _ = candidates(h, seen)
    q = np.arange(len(i))
    actor = h[r, k, i]
    order = (1 - i[:, None] // 5) * 5 + np.arange(5)
    others = h[r[:, None], k[:, None], order]
    distance = norm(others[:, :, :3] - actor[:, None, :3])
    bearing = unit(others[:, :, :2] - actor[:, None, :2])
    sep = unit(h[r, k, a, :2] - actor[:, :2])
    allowed = (others[:, :, 5] > 0) & ~seen[r[:, None], k[:, None], i[:, None], order] & (distance <= 1600)
    allowed &= (dot(bearing, face(actor)[:, None]) <= np.cos(np.deg2rad(25))) & (
        dot(bearing, sep[:, None]) <= np.cos(np.deg2rad(30))
    )
    sound = np.load(OUT / "demosound-local.npz")
    messages = sound["events"][:, :, :, 1]

    def count(age, who):
        g = k - age
        m = messages[r[:, None], step_bin(g[:, None]), order]
        alpha = m[:, :, 1, None] / 32
        listener = h[r, g, who, None, :3] * (1 - alpha) + h[r, g - 1, who, None, :3] * alpha
        return m[:, :, 0] * (norm(listener - m[:, :, 3:6]) <= m[:, :, 2])

    actual = count(0, i)
    earlier = count(1, i)
    alt = rotate(h[r, k, :, 5] > 0)[q, i]
    other = count(0, alt)
    broad = messages[r[:, None], step_bin(k[:, None]), order, 0]
    in_range = allowed & (actual > 0)
    b = order[:, 0] + np.where(in_range, distance, np.inf).argmin(1)
    live = h[r, k + 1, :, 5] > 0
    use = in_range.any(1) & live[q, i] & live[q, a] & live[q, b]
    assert sound["available"][r[use]].all()
    data = dict(
        r=r,
        k=k,
        i=i,
        a=a,
        b=b,
        enemy=order,
        eligible=allowed,
        steps=actual,
        older=earlier,
        other=other,
        broad=broad,
        in_range=in_range,
        alternative=alt != i,
    )
    return {key: v[use] for key, v in data.items()}


def build(d, h):
    h = h[:, -9:]
    past = dict(np.load(OUT / "pastview-local.npz"))
    seen = past["possible"]
    t = cohort(h, seen)
    r, k, i, a, b, enemy = [t[key] for key in ("r", "k", "i", "a", "b", "enemy")]
    now = k + 1
    q = np.arange(len(i))
    old = h[r, k, i]
    actor = h[r, now, i]
    way_a = unit(h[r, k, a, :2] - old[:, :2])
    way_b = unit(h[r, k, b, :2] - old[:, :2])
    fa, fb = dot(face(actor), way_a), dot(face(actor), way_b)
    changed = (fb >= np.cos(np.deg2rad(20))) & (fb > fa)
    hold = (fa >= np.cos(np.deg2rad(20))) & (fa >= fb)
    valid = h[r[:, None], now[:, None], enemy, 5] > 0
    event = events(d, np.repeat(r, 5), np.repeat(now, 5), np.repeat(i, 5), enemy.ravel())
    lag = event["lag"].reshape(-1, 5)
    first = lag.min(1)
    ties = (first <= 128) & (((lag == first[:, None]).sum(1) > 1) | event["tie"].reshape(-1, 5)[q, lag.argmin(1)])
    contact = (first <= 128) & ~ties
    target = contact[:, None] & (lag == first[:, None])
    assert not (target & ~valid).any()
    own = target & event["side"].reshape(-1, 5)
    prior = event["prior"].reshape(-1, 5)
    shooter = event["guns"](enemy.ravel(), 0).reshape(-1, 5)
    personal = event["guns"](np.repeat(i, 5), 0).reshape(-1, 5)
    prior_fire = event["guns"](enemy.ravel(), 32).reshape(-1, 5)
    other_contacts = event["contacts"](enemy.ravel(), np.repeat(i, 5), 0).reshape(-1, 5, 2)
    hidden = ~seen[r, now, i, b] & ~seen[r, now, b, i]
    # Only the two fields below repurpose the lattice gun cue interface.
    # Weapon discharges in the interval after setup retain their original meaning.
    t.update(
        A=a % 5,
        B=b % 5,
        now=now,
        old=old,
        actor=actor,
        gun=t["in_range"],
        discharge=t["steps"],
        changed=changed,
        hidden=hidden,
        hold=hold,
        valid=valid,
        contact=contact,
        target=target,
        own=own,
        victim=target & ~own,
        ties=ties,
        first=first,
        prior=prior,
        shooter=shooter,
        personal=personal,
        prior_fire=prior_fire,
        other_contacts=other_contacts,
    )
    lattice.audit(dict(t, discharge=prior_fire))
    return t, past


def train(d, h, t, past):
    # Reuse the prior geometric model and strict grouped refit, retaining
    # its full hazard model for each geometric comparison. Cue variants
    # all share the forward+lateral probability that any exchange occurs.
    forms, hazards = lattice.design(d, h, t, past)
    keep = ("history", "forward", "lateral", "swap_side", "both")
    bank = {key: forms[key] for key in keep}
    mass = dict(
        history=hazards["base"],
        forward=hazards["forward"],
        lateral=hazards["lateral"],
        swap_side=hazards["swap_side"],
        base=hazards["both"],
    )

    def stitch(blocks):
        return tuple(np.concatenate([x, z], axis=2) for x, z in zip(bank["both"], blocks))

    for key in ("actual", "wrong", "lag", "peer", "previous", "motion"):
        bank[key] = stitch(tuple(x[:, :, b.shape[2] :] for x, b in zip(forms[key], forms["history"])))
    # Rebuild the source+turn block for a different listener, unrestricted
    # step messages and genuine prior discharges, marking each nearest
    # surviving eligible source. The originally selected B never changes.
    k, r, i, enemy = [t[key] for key in ("k", "r", "i", "enemy")]
    old = t["old"]
    new = t["actor"]
    delta = h[r[:, None], k[:, None] - 9, enemy, :3] - old[:, None, :3]
    axis = unit(delta[:, :, :2])
    start = face(old)[:, None]
    end = face(new)[:, None]
    cos = dot(end, axis)
    turn = dot(end - start, axis)
    A = t["A"][:, None]
    slot = np.arange(5)
    change = (cos >= np.cos(np.deg2rad(20))) & (cos > cos[np.arange(len(r))[:, None], A])

    def role(count):
        active = t["valid"] & t["eligible"] & (count > 0)
        nearest = np.where(active, norm(delta), np.inf).argmin(1)
        marked = active & (slot == nearest[:, None])
        specific = marked & change
        return 0.4 * np.stack(
            [
                count > 0,
                count.clip(max=4) / 4,
                marked,
                turn,
                lock(cos),
                change,
                turn * marked,
                lock(cos) * marked,
                specific,
                (slot == A) * specific.any(1)[:, None],
                (count > 0) * turn,
            ],
            axis=2,
        )

    np.testing.assert_allclose(role(t["steps"]), bank["actual"][0][:, :, -11:], atol=1e-7)
    for key in ("other", "broad", "prior_fire"):
        cue = role(t[key])
        bank[key] = stitch((cue, cue))
    del forms
    return lattice.forecast(d, t, bank, mass)


def compute():
    d, h = development()[:2]
    t, past = build(d, h)
    pred = train(d, h, t, past)
    # Only local predictions and IDs, never shipped replay data.
    np.savez(
        OUT / "apexstep-local.npz",
        **{k: t[k] for k in ["r", "i", "k", "a", "b", "possible", "blocked"]},
        **{k: p[0] for k, p in pred.items()},
    )
    return d, t, pred


def evaluate(d, t, pred):
    r = t["r"]
    q = np.arange(len(r))
    a, b = t["A"], t["B"]
    shifted, hidden = t["changed"], t["hidden"]
    move = shifted & hidden
    quiet = (t["prior_fire"][q, b] == 0) & (t["shooter"][q, b] == 0)
    calm = quiet & (t["personal"][:, 0] == 0) & (t["old"][:, 5] == t["actor"][:, 5])
    open_a = t["possible"][q, a]
    open_b = t["possible"][q, b]
    blocked = t["blocked"][q, a] & t["blocked"][q, b]
    turns = t["target"][q, b]
    hit = t["contact"]
    which = t["target"].argmax(1)
    y = t["own"].any(1)
    round_id = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    order = np.lexsort((t["i"], t["k"], d.seconds.to_numpy()[r]))

    def first(keep):
        u = order[keep[order]]
        selected = u[np.unique(round_id[u], return_index=True)[1]]
        return np.isin(q, selected)

    masks = dict(
        all=r >= 0,
        first=first(r >= 0),
        anchor=t["k"] == 7,
        shifted=shifted,
        hidden_turn=move,
        first_hidden=first(move),
        anchor_hidden=move & (t["k"] == 7),
        quiet_turn=move & quiet,
        calm_turn=move & calm,
        shot_turn=move & ~quiet,
        fresh_turn=move & (t["older"][q, b] == 0),
        hold=hidden & t["hold"],
        neither=hidden & ~t["hold"] & ~shifted,
        alternate=t["alternative"] & t["alternate"],
        b_line=move & open_b,
        a_line=move & open_a,
        only_a=move & open_a & ~open_b,
        only_b=move & ~open_a & open_b,
        both_lines=move & open_a & open_b,
        no_lines=move & ~open_a & ~open_b,
        blocked=move & blocked,
        new_a=move & blocked & open_a,
        new_b=move & blocked & open_b,
    )
    truth = np.c_[t["own"], t["victim"], ~hit]
    rows = []
    tests = [("both", ref) for ref in ["history", "forward", "lateral", "swap_side"]] + [
        ("actual", ref)
        for ref in ["both", "lag", "wrong", "motion", "previous", "peer", "other", "broad", "prior_fire"]
    ]
    errors = {}
    for name, (p, rank, side) in pred.items():
        p_b = p[q, b] + p[q, b + 5]
        errors[name] = dict(
            joint=((p - truth) ** 2).sum(1),
            identity=((rank - t["target"]) ** 2).sum(1),
            direction=(side[q, which] - y) ** 2,
            stepper=(p_b - turns) ** 2,
            who_b=(side[q, b] - y) ** 2,
        )
    for scope, mask in masks.items():
        for task, sel in dict(
            joint=mask, stepper=mask, identity=mask & hit, direction=mask & hit, who_b=mask & turns
        ).items():
            if sel.sum() < 40:
                continue
            compare = bootstrap(d, r[sel])
            for model, ref in tests:
                if scope not in ("all", "hidden_turn") and not (
                    scope in ("first", "anchor", "blocked", "quiet_turn", "alternate", "first_hidden")
                    and (
                        (model == "both" and ref in ("history", "swap_side", "lateral"))
                        or (model == "actual" and ref in ("both", "wrong", "other"))
                    )
                    and task in ("joint", "identity", "stepper")
                ):
                    continue
                u = errors[ref][task][sel]
                v = errors[model][task][sel]
                rows.append(
                    dict(
                        scope=scope,
                        task=task,
                        model=model,
                        ref=ref,
                        n=sel.sum(),
                        base=u.mean(),
                        brier=v.mean(),
                        **compare(u - v),
                    )
                )

    def describe(scope, mask, model="both"):
        if not mask.any():
            return
        p = pred[model][0]
        estimate = p[q, b] + p[q, b + 5]
        z = mask & turns
        by = mask & hit
        rows.append(
            dict(
                scope=scope,
                task="counts",
                model=model,
                n=mask.sum(),
                windows=len(np.unique(r[mask])),
                series=d.series.iloc[r[mask]].nunique(),
                stepper_deal=t["own"][mask, b[mask]].sum(),
                stepper_take=t["victim"][mask, b[mask]].sum(),
                prior_deal=t["own"][mask, a[mask]].sum(),
                prior_take=t["victim"][mask, a[mask]].sum(),
                other=(by & ~turns & ~t["target"][q, a]).sum(),
                none=(mask & ~hit).sum(),
                tie=(mask & t["ties"]).sum(),
                p_step=estimate[mask].mean(),
                obs_step=z.sum() / mask.sum(),
                p_deal=p[mask, b[mask]].mean(),
                p_take=p[mask, b[mask] + 5].mean(),
                prior_risk=p[mask, a[mask] + 5].mean(),
                lead_1s=(z & (t["first"] >= 64)).sum(),
                median_s=np.median(t["first"][z]) / 64 if z.any() else np.nan,
            )
        )

    for scope, mask in masks.items():
        describe(scope, mask)
    for model in ("history", "both", "actual"):
        p = pred[model][0]
        estimate = p[q, b] + p[q, b + 5]
        for label, subset in [("all", q >= 0), ("hidden", move)]:
            for lo, hi in zip([0, 0.05, 0.1, 0.2, 0.4], [0.05, 0.1, 0.2, 0.4, 1.01]):
                describe(f"{label}_bin{int(100 * lo)}", subset & (estimate >= lo) & (estimate < hi), model)
            for threshold in (0.2, 0.4):
                describe(f"{label}_alert{int(100 * threshold)}", first(subset & (estimate >= threshold)), model)
    return pd.DataFrame(rows)


def main():
    d, t, pred = compute()
    evaluate(d, t, pred).to_csv(OUT / "apexstep.csv", index=False, float_format="%.9g")


if __name__ == "__main__":
    main()
