"""Consequences of fixed .50 first-per-round spectator calls.

Gun hits use firearm damage labels. Kills use all recorded player_death
causes with exact attacker attribution. Exclude same-tick killer deaths
and kills after death. Swift trade requires a different living ally of
the victim killing the killer 1..128 ticks later, alive through that tick.
All outcomes stop at round end. Count one call even if both endpoints die.
Other fight means any other opposing pair, possibly sharing a player.
"""

import numpy as np
import pandas as pd
from defuseaudit16 import round_limits
from gaplanes16 import calls
from history16 import OUT, load_forecasts


def main():
    d = load_forecasts()[0]
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    sec = d.seconds.to_numpy()
    death = np.load(OUT / "outcomes-local.npz")
    gun = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")
    live = np.load(OUT / "finepose-local.npy", mmap_mode="r")[: len(d), -1, :, 5] > 0
    end = round_limits(d)
    rows = []
    for split in ("teams", "maps"):
        for model, key, gate in [("gaplanes", "forward", "quiet_forward"), ("gaplanehold", "both", "quiet")]:
            z = np.load(OUT / f"{model}-{split}-local.npz")
            ix = calls(rd[z["r"]], sec[z["r"]], z[key], z[gate], 0.5)
            r, i, j = [z[k][ix] for k in ("r", "i", "j")]
            assert len(ix) == dict(teams=dict(forward=329, both=336), maps=dict(forward=332, both=338))[split][key]
            u = np.arange(len(ix))
            assert live[r, i].all() and live[r, j].all()
            raw = death["when"][r]
            assert (raw <= end[r, None]).all()
            when = np.where(raw > 0, raw, 321)
            who = death["who"][r]
            gunlag = gun[r, :, :, 0]
            times = np.where(gunlag > 0, gunlag, 321)
            a, b = times[u, i, j], times[u, j, i]
            lag = np.minimum(a, b)
            hit = lag <= 192
            times[u, i, j] = 321
            times[u, j, i] = 321
            other = times.min((1, 2))
            first_death = when.min(1)
            pair_death = np.minimum(when[u, i], when[u, j])
            # Each column is a distinct possible victim.
            victim = np.c_[i, j]
            killer = victim[:, ::-1]
            vtime = when[u[:, None], victim]
            ktime = when[u[:, None], killer]
            direct = (who[u[:, None], victim] == killer) & (vtime <= 320)
            good = direct & (ktime > vtime)
            kill = np.where(good, vtime, 321).min(1)
            assert (good.sum(1) <= 1).all()
            pair = kill <= 192
            trader = who[u[:, None], killer]
            traded = (
                good
                & (vtime <= 192)
                & (ktime <= vtime + 128)
                & (trader >= 0)
                & (trader != victim)
                & (trader // 5 == victim // 5)
            )
            trader_alive = live[r[:, None], trader.clip(min=0)]
            ttime = when[u[:, None], trader.clip(min=0)]
            strict = traded & trader_alive & (ttime > ktime)
            trade = strict.any(1)
            for scope, mask in dict(all=u >= 0, pair_hit=hit, no_pair_hit=~hit).items():

                def count(flag, mask=mask):
                    return (mask & flag).sum()

                def median(values, include, mask=mask):
                    m = include & mask
                    return np.median(values[m]) / 64 if m.any() else np.nan

                rows.append(
                    dict(
                        split=split,
                        model=key,
                        scope=scope,
                        calls=mask.sum(),
                        hits=count(hit),
                        hit_ties=count(hit & (a == b)),
                        hit_lead_s=median(lag, hit),
                        hit_one_s=count(hit & (lag >= 64)),
                        other_hit3=count(other <= 192),
                        other_before_hit=count(hit & (other < lag)),
                        other_tied_hit=count(hit & (other == lag)),
                        death_before_hit=count(hit & (first_death < lag)),
                        any_death3=count(first_death <= 192),
                        any_death5=count(first_death <= 320),
                        endpoint_death3=count(pair_death <= 192),
                        endpoint_death5=count(pair_death <= 320),
                        both_dead5=count(vtime.max(1) <= 320),
                        raw_pair_kill3=count((direct & (vtime <= 192)).any(1)),
                        killer_tie3=count((direct & (vtime <= 192) & (ktime == vtime)).any(1)),
                        posthumous3=count((direct & (vtime <= 192) & (ktime < vtime)).any(1)),
                        pair_kill3=count(pair),
                        pair_kill5=count(kill <= 320),
                        killer_tie5=count((direct & (ktime == vtime)).any(1)),
                        posthumous5=count((direct & (ktime < vtime)).any(1)),
                        kill_lead_s=median(kill, pair),
                        kill_one_s=count(pair & (kill >= 64)),
                        death_before_kill=count(pair & (first_death < kill)),
                        other_before_kill=count(pair & (other < kill)),
                        raw_trade=count(traded.any(1)),
                        trader_tie=count((traded & (ttime == ktime)).any(1)),
                        trader_dead=count((traded & (~trader_alive | (ttime < ktime))).any(1)),
                        trade=count(trade),
                        trade_lag_s=median(np.where(strict, ktime - vtime, 0).sum(1), trade),
                        short_trade_window=count(pair & (end[r] < kill + 128)),
                    )
                )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "gaplanefate.csv", index=False)
    print(table.query("scope=='all'").T.to_string())
    print(table.query("scope=='no_pair_hit'")[["split", "model", "pair_kill3", "pair_kill5"]])


if __name__ == "__main__":
    main()
