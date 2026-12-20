"""Generate private offline spectator cards from held-map warning scores.
Run after dueldesk16.py and gapwarning16.py. Local replay identifiers only.
"""

from html import escape

import numpy as np
from dueldesk16 import STYLE
from gapcall16 import choose
from history16 import OUT, load_forecasts


def main():
    z = np.load(OUT / "gapwarning-maps-local.npz")
    r, p = z["r"], z["multi_state"]
    frame = load_forecasts()[0].iloc[r].reset_index(drop=True)
    rd = frame.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    calls = choose(rd, frame.seconds.to_numpy(), p >= 0.3)
    selected = frame.iloc[calls].copy()
    selected["score"] = p[calls]
    # Future fields are only used inside the outcome reveal.
    shot = np.load(OUT / "nextfire-local.npy")[r[calls]]
    hit = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")[r[calls], :, :, 0]
    selected["shot"] = np.where(shot > 0, shot, 193).min(1)
    selected["hit"] = np.where(hit > 0, hit, 193).min((1, 2))
    timely = (selected.shot >= 32) & (selected.shot <= selected.hit) & (selected.hit <= 192)
    assert len(calls) == 502 and timely.sum() == 211
    folder = OUT / "dueldesk_local"
    nav = []
    cards = []
    for n, ((series, demo), group) in enumerate(selected.groupby(["series", "demo"], sort=False), 1):
        key = (str(series) + "/" + demo).replace("/", "_")
        bounds = np.load(OUT / "smokecenters_local" / (key + ".npz"))["rounds"]
        name = escape(str(group["map"].iloc[0]))
        nav.append(f'<a href="#d{n}">{n} · {name}</a>')
        cards.append(f'<h2 id="d{n}">{name} · {escape(demo)}</h2>')
        for row in group.sort_values("round").itertuples():
            tick = int(bounds[row.round - 1, 0] + 64 * row.seconds)
            cards.append(
                f"<article><small>R{row.round} · demo tick {tick}</small>"
                f"<h2>Watch for a firefight · {row.score:.1%}</h2>"
                "<p>Will the next shot be at least half a second away, with gun damage by three seconds?</p>"
                "<details><summary>Reveal the replay</summary>"
            )

            def lag(t):
                return f"+{t / 64:.3f} s" if t <= 192 else "none within three seconds"

            result = "Met both conditions" if timely.loc[row.Index] else "Miss"
            cards.append(
                f"<p>{result} · Next shot {lag(row.shot)} · Opposing damage {lag(row.hit)}</p></details></article>"
            )
        cards.append("<a href=#top>Back to top</a>")
    intro = """<h1>Before the next shot</h1><p>Offline spectator exercise · held-map development samples.
    Pause at the listed tick. Check the angles each team covers. Hidden information is included.
    The next firearm discharge anywhere counts. Damage can come from a different shooter.
    Both times are relative to the forecast. Earlier shots count as misses.</p>
    <p>First score reaching 30% per round · 502 calls in 772 eligible rounds · 211 met both conditions.</p>
    <a href="index.html">Duel review</a>"""
    (folder / "warnings.html").write_text(
        STYLE + intro + "<nav>" + "".join(nav) + "</nav>" + "".join(cards) + "</body></html>"
    )
    index = folder / "index.html"
    content = index.read_text()
    if "warnings.html" not in content:
        link = '<p><a href="warnings.html">Before the next shot · 502 spectator forecasts</a></p>'
        index.write_text(content.replace("<nav>", link + "<nav>", 1))
    print(len(nav), len(calls), timely.sum())


if __name__ == "__main__":
    main()
