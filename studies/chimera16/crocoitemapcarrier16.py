"""Impact carrier vs the closest T. Refit each control in development."""

import numpy as np
import pandas as pd
from crocoitemaproute16 import approach, at, designs, refresh, rotate
from crocoitemapscore16 import cohort, development, e, g, inventory, m, sample, setup


def features(d, z):
    use = cohort(z)
    core = designs(d, z)
    x = core["full"][use]
    a = at(z, 16)[use]
    live = a[:, :, 5] > 0
    kit = inventory(z)
    holder = (kit[:, :, 0] > 0) & live
    draw = (kit[:, :, 12] == 3).any(1)
    peer = rotate(live)
    row = np.arange(len(x))
    clear = refresh(z)[use, 1, 5:, :5, 0].any(1)

    def route(h):
        return approach(d, dict(x=at(z, h)[use, None].repeat(2, axis=1), r=z["r"][use], live=live))[:, :, :, 0]

    now, old = route(16), route(-16)

    def make(mode):
        flag = holder if mode != "swap" else holder[row[:, None], peer]
        carrier = flag[:, :5]
        u = (carrier[:, :, None] * now[:, :5]).sum(1)
        v = (carrier[:, :, None] * old[:, :5]).sum(1)
        near = u.argmax(1)
        other = 1 - near
        dist = u[row, near]
        station = now[row, :, near]
        escort = (station[:, :5] * ~carrier).max(1)
        defense = station[:, 5:].max(1)
        contest = dist * (1 - defense)
        val = [x, carrier.any(1), dist, dist**2, u[row, other], dist * escort, contest, dist * defense**2]
        if mode != "still":
            val.extend([dist - v[row, near], (dist - v[row, near]) * dist])
        if mode != "blind":
            val.extend([(carrier * clear).any(1), (carrier * a[:, :5, 5]).sum(1) / 100])
        if mode != "noselect":
            val.append(draw)
        return np.column_stack(val)

    return dict(
        route=x, selected=np.c_[x, draw], **{k: make(k) for k in ("full", "noselect", "swap", "still", "blind")}
    )


def fit(x, y, cv):
    p = np.zeros(len(y))
    for tr, te in zip(*cv, strict=True):
        a, st = m.transform(x, tr)
        p[te] = m.expit(st(x[te]) @ m.logistic(a, y[tr], penalty=120))
    return p


def main():
    z = sample()
    d = development()[0]
    b, units, free, lag = setup(z)
    xx = features(d, z)
    rows = []
    for split, cv in g.clocks(d, dict(r=np.array([], int)), b["r"]):
        for sec in (8, 12):
            y = (lag <= 64 * sec).astype(float)
            ps = {k: fit(x, y, cv) for k, x in xx.items()}
            for scope, (r, reduce) in units.items():
                meta = d.iloc[r].reset_index(drop=True)
                loss = {k: reduce(((val - y) ** 2)[:, None]) for k, val in ps.items()}
                for k, v in loss.items():
                    if k != "full":
                        g.summarize(rows, meta, "carrier", split, scope, k + "_vs_full", [str(sec)], v, loss["full"])
            for k in ("route", "full", "swap"):
                for cut in (0.5, 0.6, 0.7, 0.8):
                    p = ps[k]
                    sel = e.first_crossing(b, np.where(free, p, -1), cut)
                    if not len(sel):
                        continue
                    good = sel[y[sel] > 0]
                    rows.append(
                        dict(
                            panel="alert",
                            split=split,
                            scope="unselected",
                            design=k,
                            endpoint=str(sec),
                            cut=cut,
                            n=len(sel),
                            eligible=len(units["unselected"][0]),
                            hits=len(good),
                            forecast=p[sel].mean(),
                            observed=y[sel].mean(),
                            lead=np.median(lag[good]) / 64 if len(good) else np.nan,
                        )
                    )
                    if split == "strict" and k == "full" and cut == 0.7 and sec == 12:
                        for q in sel[:10]:
                            info = d.iloc[b["r"][q]]
                            print(info.demo, info["round"], b["t"][q] + 16, p[q], lag[q] / 64, info.win)
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitemapcarrier.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
