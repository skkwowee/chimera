"""Build a local, offline review deck from held-map development predictions.
Run after allcompete16, allspace16 and allgate16 --extra. No network or JS.
"""

from html import escape

import numpy as np
from history16 import OUT, load_forecasts

STYLE = """<!doctype html><html lang=en><meta charset=utf-8>
<meta name=viewport content="width=device-width, initial-scale=1">
<title>Chimera · Duel review</title><style>
body{background:#101822;color:#e2ebf4;font:17px/1.55 system-ui;margin:3rem auto;max-width:760px;padding:0 18px}
article{background:#1a2736;border:1px solid #394b60;border-radius:14px;margin:18px 0;padding:22px}
h1,h2,p{margin:0 0 .65em}h2{font-size:1.15em}small{color:#b0c4dc}summary,a{color:#7de4d5;cursor:pointer}b{color:#ffc372}
nav{display:flex;flex-wrap:wrap;gap:.8em} summary:focus-visible,a:focus-visible{outline:2px solid white}
#only:checked ~ main article.quiet{display:none}details{border-top:1px solid #405266;padding-top:.75em}
</style><body id=top>"""


def slot(k):
    return ("T" if k < 5 else "CT") + str(k % 5 + 1)


def forecast(i, j, h, hp, reply, support):
    lines = [f"<h2>{slot(i)} hits {slot(j)} · {hp} HP left</h2>"]
    if hp:
        lines.append(f"<p>Can {slot(j)} hit back before another hit from {slot(i)}? <b>{reply:.1%}</b></p>")
    lines.append(
        f"<p>Can a teammate hit {slot(i)} before {slot(i)} hits any teammate of {slot(j)}? "
        f"<b>{support:.1%}</b> · Watch {slot(h)}.</p>"
    )
    return "".join(lines)


def reveal(a, b, one, two):
    lag = min(a, b)
    if lag == 33:
        return "No damage in this exchange."
    result = "Both directions on the same tick" if a == b else one if a < b else two
    return f"{result} (+{lag * 1000 / 64:.0f} ms)."


def main():
    d = load_forecasts()[0]

    def data(key):
        return dict(np.load(OUT / (key + "-local.npz")))

    z = data("allhit")
    p = data("allcompete-maps")
    g = data("allgateextra-maps")
    s = data("allspace-maps")
    for key in ("ev", "keep"):
        for other in (s, g):
            np.testing.assert_array_equal(p[key], other[key])
    ev = p["ev"]
    keep = p["keep"]
    best = g["best"]
    np.testing.assert_array_equal(s["rev"][best], np.arange(len(ev)))
    top = s["k"][best]
    hp = np.load(OUT / "allseverity-local.npy")[ev, 0]
    reply = p["return_first_aim"]
    support = g["cal"]
    j = z["j"][ev]
    i = z["i"][ev]
    rc = keep & (hp > 0) & (reply >= 0.4)
    sc = keep & (support >= 0.2)
    a, b = [z[key][ev, j] for key in ("reply", "incoming")]
    u, v = [z[key][ev[s["rev"]], s["k"]] for key in ("reply", "incoming")]
    c, f = [np.minimum.reduceat(x, s["start"]) for x in (u, v)]
    assert (rc.sum(), (rc & (a < b)).sum()) == (332, 164)
    assert (sc.sum(), (sc & (c < f) & (u[best] == c)).sum()) == (227, 81)
    pages = []
    names = []
    for number, ((series, demo), rows) in enumerate(d.groupby(["series", "demo"], sort=False), 1):
        ix = np.flatnonzero(keep & np.isin(z["r"][ev], rows.index))
        if not len(ix):
            continue
        key = (str(series) + "/" + demo).replace("/", "_")
        bounds = np.load(OUT / "smokecenters_local" / (key + ".npz"))["rounds"]
        cards = []
        for m in ix[np.lexsort((z["tick"][ev[ix]], z["r"][ev[ix]]))]:
            e = ev[m]
            rnd = int(d.iloc[z["r"][e]]["round"])
            tick = int(bounds[rnd - 1, 0]) + int(z["tick"][e])
            call = rc[m] or sc[m]
            cards.append(
                f'<article class="{"flag" if call else "quiet"}"><small>R{rnd} · demo tick {tick} · '
                f"{'Flagged' if call else 'Below thresholds'}</small>"
            )
            cards.append(forecast(i[m], j[m], top[m], hp[m], reply[m], support[m]))
            cards.append("<details><summary>Reveal next half-second</summary>")
            if hp[m]:
                cards.append("<p>Duel · " + reveal(a[m], b[m], slot(j[m]) + " hit back", "Shooter hit again") + "</p>")
            lo = s["start"][m]
            hi = s["start"][m + 1] if m + 1 < len(ev) else len(u)

            def names_at(t, lo=lo, hi=hi):
                return " + ".join(slot(k) for k in s["k"][lo:hi][t[lo:hi] == t[lo:hi].min()])

            cards.append(
                "<p>Support · "
                + reveal(c[m], f[m], names_at(u) + " hit the shooter", "Shooter hit " + names_at(v))
                + "</p></details></article>"
            )
        names.append(f"{number:02} · {escape(str(rows['map'].iloc[0]))}")
        pages.append(f"<h2>{escape(demo)}</h2>" + "".join(cards))
    assert len(pages) == 35 and sum(x.count("<article") for x in pages) == 4434
    folder = OUT / "dueldesk_local"
    folder.mkdir(exist_ok=True)
    nav = "<nav>" + "".join(f'<a href="{n}.html">{name}</a>' for n, name in enumerate(names, 1)) + "</nav>"
    for n, page in enumerate(pages, 1):
        intro = f"""<h1>Duel review · {names[n - 1]}</h1>
        <p>Offline spectator view · development only. Pause at the listed demo tick.
        Both forecasts cover firearm damage in the next 32 ticks. They can both happen.
        The support percentage covers any teammate. The watch pick ranks teammates separately.
        Flags use unrounded probabilities.</p>
        <p>Slots use round-start side and ID order. A tied exchange counts for neither side. Round can end early.</p>
        <details><summary>Switch demo</summary>{nav}</details>
        <input type=checkbox id=only checked> <label for=only>Flagged moments (duel ≥40% or support ≥20%)</label>"""
        (folder / f"{n}.html").write_text(
            STYLE + intro + "<main>" + page + "</main><a href=#top>Back to top</a></body></html>"
        )
    (folder / "index.html").write_text(
        STYLE + "<h1>Chimera · 35 development demos</h1><p>Private player review question for any hit you took, "
        "using your own recording only — where was your crosshair just before the hit, "
        "and what cover could you see?</p><h2>Spectator forecasts · includes hidden positions</h2>"
        + nav
        + "</body></html>"
    )
    print(len(pages), keep.sum(), (rc | sc).sum())


if __name__ == "__main__":
    main()
