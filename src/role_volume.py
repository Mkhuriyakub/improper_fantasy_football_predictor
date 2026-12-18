"""Vacated and returning volume: how many of a teammate's trailing touches/targets are freed this week (he is Out)
or come back this week (he returns after an absence that inflated the trailing usage of the players who covered).

Applied to the feature table after injury statuses and manual overrides are known (features.py), and usable on
historical tables for validation. Only teammates whose absence is NOT already reflected in the trailing window count:
a back who is newly Out frees all of his trailing touches to the backs who shared the window with him; one who has
already missed two games frees only the third of his trailing volume the window still contains.

RB group:  vac_touch_1  = freed touches (newly-Out RBs) if this back is the top remaining back by trailing touches,
           vac_touch_2  = the same if he is the second remaining back,
           ret_touch    = trailing touches of an RB teammate returning this week (missed 1-10 games, now not Out),
                          weighted by the share of the trailing window he missed; falls on every remaining back.
WR/TE group: vac_tgt_1 / vac_tgt_2 / ret_tgt on targets, pecking order by trailing targets among remaining WR/TE.
"""
import numpy as np
import pandas as pd

WINDOW = 3


def _window_weight_out(missed):
    """Share of a 3-game trailing window in which the absent player was still present (missed = games already missed)."""
    return float(np.clip((WINDOW - missed) / WINDOW, 0.0, 1.0))


def _window_weight_return(missed):
    """Share of the trailing window during which a returning player was absent (the inflation of his teammates' usage)."""
    return float(np.clip(min(missed, WINDOW) / WINDOW, 0.0, 1.0))


def add_role_volume(feat):
    feat = feat.copy()
    for c in ("vac_touch_1", "vac_touch_2", "ret_touch", "vac_tgt_1", "vac_tgt_2", "ret_tgt"):
        feat[c] = 0.0
    missed = (feat.weeks_since_last - 1).clip(lower=0) if "games_missed" not in feat else feat.games_missed.fillna(0)
    feat["_missed"] = missed
    out = feat.status.eq("Out")
    for (w, team), g in feat.groupby(["week", "team"]):
        for grp, vol, pfx in (("RB", "touches_l3", "touch"), ("WRTE", "targets_l3", "tgt")):
            pos_mask = g.position.eq("RB") if grp == "RB" else g.position.isin(["WR", "TE"])
            gg = g[pos_mask]
            if gg.empty:
                continue
            o = out.loc[gg.index]
            # newly-Out teammates: freed volume still inside the window; must have had a role (>= 4 touches or 2 targets)
            absent = gg[o & (gg[vol].fillna(0) >= (4 if grp == "RB" else 2))]
            freed = float((absent[vol].astype(float) * absent._missed.map(_window_weight_out)).sum()) if len(absent) else 0.0
            # returning teammates: not Out this week, missed 1-10 games, had a role before leaving
            back = gg[~o & (gg._missed.between(1, 10)) & (gg[vol].fillna(0) >= (6 if grp == "RB" else 3))]
            returning = float((back[vol].astype(float) * back._missed.map(_window_weight_return)).sum()) if len(back) else 0.0
            remaining = gg[~o & (gg._missed == 0)].sort_values(vol, ascending=False)
            if freed > 0 and len(remaining):
                feat.loc[remaining.index[0], f"vac_{pfx}_1"] = freed
                if len(remaining) > 1:
                    feat.loc[remaining.index[1], f"vac_{pfx}_2"] = freed
            if returning > 0 and len(remaining):
                feat.loc[remaining.index, f"ret_{pfx}"] = returning
    return feat.drop(columns="_missed")
