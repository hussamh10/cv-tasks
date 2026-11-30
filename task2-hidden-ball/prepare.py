"""Load a real Bundesliga match and hide the ball. Writes match_<id>.npz and truth_<id>.npz.

    python prepare.py --match J03WMX

Data: DFL open dataset (Bassek et al. 2025, CC BY 4.0), 7 matches:
J03WMX J03WN1 J03WOH J03WOY J03WPY J03WQQ J03WR9. Downloaded by kloppy on first use.

The players and the true ball come from the real match. Which frames hide the ball is
made up by the rules in hide(); real occlusion is not in this data.
"""
import argparse
import numpy as np
from kloppy import sportec


def load(match):
    ds = sportec.load_open_tracking_data(match_id=match, only_alive=False, coordinates="sportec")
    df = ds.to_df()
    home = ds.metadata.teams[0]
    ids = sorted({c[:-2] for c in df.columns if c.endswith("_x") and c != "ball_x"})
    home_ids = {p.player_id for p in home.players}
    players = np.stack([df[[f"{i}_x", f"{i}_y"]].to_numpy(float) for i in ids], 1)   # (T, P, 2), NaN = not on pitch
    team = np.array([0 if i in home_ids else 1 for i in ids])
    ball = df[["ball_x", "ball_y", "ball_z"]].to_numpy(float)
    poss = np.where(df["ball_owning_team_id"] == home.team_id, 0, 1)
    poss[df["ball_state"].astype(str).str.contains("dead").to_numpy()] = 2            # 0 home, 1 away, 2 dead
    return players, team, ball, poss, df["period_id"].to_numpy()


def hide(players, ball, poss, seed):
    rng = np.random.default_rng(seed)
    T = len(ball)
    d = np.linalg.norm(players - ball[:, None, :2], axis=2)
    hidden = (np.nan_to_num(d, nan=99) < 1.5).sum(1) >= 2            # two players around the ball
    hidden |= (ball[:, 2] > 3) & (rng.random(T) < 0.5)               # high ball, lost half the time
    for s in rng.integers(0, T - 75, T // 1500):                     # camera dropouts, 1 to 3 s, one a minute
        hidden[s:s + rng.integers(25, 76)] = True
    hidden |= np.convolve(hidden, np.ones(5), "same") >= 3           # occlusion comes in runs
    hidden |= poss == 2                                              # the data freezes a dead ball, so hide it
    det = ball[:, :2] + rng.normal(0, 0.2, (T, 2))
    det[hidden] = np.nan
    false = rng.random(T) < 0.02                                     # a boot mistaken for the ball
    for t in np.flatnonzero(false):
        on = np.flatnonzero(~np.isnan(players[t, :, 0]))
        det[t] = players[t, rng.choice(on)] + rng.normal(0, 0.3, 2)
    return det, hidden & ~false


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--match", default="J03WMX")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    players, team, ball, poss, period = load(a.match)
    det, hidden = hide(players, ball, poss, a.seed)
    np.savez(f"match_{a.match}.npz", players=players, team=team, det=det, period=period)
    np.savez(f"truth_{a.match}.npz", ball=ball, poss=poss, hidden=hidden)
    print(f"{len(ball)} frames, ball missing on {np.isnan(det[:, 0]).mean():.0%}, dead ball on {(poss == 2).mean():.0%}")
