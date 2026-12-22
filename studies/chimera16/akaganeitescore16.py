"""Akaganeite. Score player wounds and team outcomes.

Compare the player factorization to normalization over all source
and severity combinations. The ten marginal Brier scores sum across
slots, with zero loss for dead players. For comparing team outcomes
also compute the distribution implied by treating each player's
forecast as independent, including both teams. All predictions use
development holdouts. Bootstrap intervals keep predictions fixed.
"""

import numpy as np
import pandas as pd
from akaganeiteburden16 import DROP, A, B, label
from akaganeiteburden16 import FILE as TEAM
from akaganeiteinjury16 import FILE as HARM
from akaganeiteinjury16 import OUT, development, injury, read
from ferberitescore16 import STEP, assess_one, gather, slices


def person(q):
    directed = q[:, :, :15].reshape(-1, 10, 5, 3)
    damage = directed.sum(2)
    return dict(
        joint=q,
        source=np.concatenate([directed.sum(3), q[:, :, 15:]], 2),
        injury=np.concatenate([q[:, :, 15:], damage], 2),
        wound=damage[:, :, :2].sum(2),
        heavy=damage[:, :, 1],
        lost=damage[:, :, 2],
        contact=damage.sum(2),
    )


# Rows are the six possible team states so far. Columns are none,
# light, heavy, gun death for the next player.
TRANSITION = np.eye(6)[np.array([[0, 1, 2, 3], [1, 1, 2, 4], [2, 2, 2, 4], [3, 4, 4, 5], [4, 4, 4, 5], [5, 5, 5, 5]])]


def independent(q):
    v = person(q)["injury"].reshape(len(q), 2, 5, 4)
    out = np.zeros((len(q), 2, 6))
    out[:, :, 0] = 1.0
    for j in range(5):
        out = np.einsum("bsi,bsj,ijk->bsk", out, v[:, :, j], TRANSITION, optimize=True)
    law = (out[:, 0, :, None] * out[:, 1, None, :]).reshape(len(q), 36)
    np.testing.assert_allclose(law.sum(1), 1, atol=3e-6)
    return law


def team(q):
    return dict(
        joint=q,
        any=1 - q[:, 0],
        both=q @ ((A > 0) & (B > 0)),
        hurt=q @ ((A > 0) & (B == 0)),
        risk=q @ ((B > 0) & (A == 0)),
        death=q @ ((A >= 3) | (B >= 3)),
        wounds=q @ (((A > 0) | (B > 0)) & (A < 3) & (B < 3)),
        balance=q @ np.eye(5)[DROP[A] - DROP[B] + 2],
        deaths=q @ np.eye(9)[3 * DROP[A] + DROP[B]],
    )


def laws(z, s):
    q = gather(TEAM, z, s)
    raw = gather(HARM, z, s)
    for k in ("stage", "direct"):
        q[k + "_product"] = independent(raw[k])
    q["half"] = (q["death"] + q["wound"]) / 2
    return q


def main():
    z = read()
    frame = development()[0].iloc[z["r"]].reset_index(drop=True)
    y, t, _ = injury(z)
    idx, _, _, _ = label(z, y, t)
    actual = np.eye(36)[idx]
    np.testing.assert_allclose(actual, independent(y), atol=1e-6)
    rows = []
    for s in ("strict", "teams", "maps"):
        for prefix, fn, a, q, main in [
            ("player", person, y, gather(HARM, z, s), "stage"),
            ("team", team, actual, laws(z, s), "wound"),
        ]:
            truth = fn(a)
            for task, b in truth.items():
                if prefix == "player":
                    p = {k: person(v)[task] for k, v in q.items()}
                else:
                    p = {k: team(v)[task] for k, v in q.items()}
                for dt in STEP:
                    if dt != 16 and s != "strict":
                        continue
                    for tag, m in slices(z, dt):
                        if tag != "tick16" and task not in ("joint", "lost", "balance", "death"):
                            continue
                        keep = {
                            k: v
                            for k, v in p.items()
                            if tag == "tick16"
                            or k in ("stage", "direct", "wrong", "mute", "frozen", "wound", "death", "direct_product")
                        }
                        assess_one(rows, z, frame, s, m, tag, prefix + "_" + task, b, keep, main)
            print(s, prefix, len(rows), flush=True)
            del q, p, keep
    pd.DataFrame(rows).to_csv(OUT / "akaganeitescore.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
