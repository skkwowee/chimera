"""Cover forecasts at impact with minimum warning times, for spectator replay only."""

from reefdeck16 import build


def policies(z):
    for key, cut, minimum, projected in [
        ("forward_half", 0.20, 32, True),
        ("forward", 0.35, 0, True),
        ("forward_late", 0.08, 64, True),
        ("forward_half", 0.20, 32, False),
        ("forward", 0.35, 0, False),
        ("forward_late", 0.08, 64, False),
    ]:
        yield z[key], cut, z["potential"] if projected else True, minimum, dict(projected_only=projected)


if __name__ == "__main__":
    build(
        study="inlet",
        policies=policies,
        impact=True,
        title="Who covers the shooter?",
        labels=[
            f"{scope} · {target}"
            for scope in ["Projected opening", "All injuries"]
            for target in ["20% at 0.5–2s", "35% at 0–2s", "8% at 1–2s"]
        ],
    )
