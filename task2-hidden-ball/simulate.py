"""Simulate a toy match. Writes match.npz (what you see) and truth.npz (the answer).

    python simulate.py --seed 0
"""
import argparse
import numpy as np

FPS, T = 25, 3000                 # 2 minutes
W, H = 105.0, 68.0                # pitch, metres
N = 10                            # players: 0-4 team 0, 5-9 team 1
PASS_SPEED = 15.0                 # m/s


def simulate(seed):
    rng = np.random.default_rng(seed)
    team = np.array([0] * 5 + [1] * 5)

    # players: smooth random walks
    pos = np.zeros((T, N, 2))
    pos[0] = rng.uniform([10, 5], [W - 10, H - 5], (N, 2))
    vel = np.zeros((N, 2))
    for t in range(1, T):
        vel = 0.95 * vel + rng.normal(0, 0.25, (N, 2))
        vel = np.clip(vel, -6, 6)
        pos[t] = np.clip(pos[t - 1] + vel / FPS, [1, 1], [W - 1, H - 1])

    # ball: carried by a player, or travelling in a pass
    ball = np.zeros((T, 2))
    owner = np.full(T, -1)                 # player carrying, -1 = in flight
    poss = np.zeros(T, int)                # team in possession
    p = int(rng.integers(N)); flight_to = None
    carry_left = rng.integers(25, 100)
    ball[0] = pos[0, p]
    for t in range(T):
        if flight_to is None:
            ball[t] = pos[t, p] + rng.normal(0, 0.3, 2)
            owner[t] = p
            carry_left -= 1
            if carry_left <= 0:            # pass: 75% to a teammate
                mates = [q for q in range(N) if q != p and team[q] == team[p]]
                opps = [q for q in range(N) if team[q] != team[p]]
                flight_to = int(rng.choice(mates if rng.random() < 0.75 else opps))
        else:
            prev = ball[t - 1]
            d = pos[t, flight_to] - prev
            dist = np.linalg.norm(d)
            if dist < PASS_SPEED / FPS:
                p, flight_to = flight_to, None
                carry_left = rng.integers(25, 100)
                ball[t] = pos[t, p]; owner[t] = p
            else:
                ball[t] = prev + d / dist * PASS_SPEED / FPS
        # possession changes only when someone controls the ball
        poss[t] = team[p]

    # detector: noisy, hidden in crowds and in camera dropouts, some false hits
    det = ball + rng.normal(0, 0.2, (T, 2))
    hidden = np.zeros(T, bool)
    for t in range(T):
        near = np.linalg.norm(pos[t] - ball[t], axis=1) < 1.5
        if near.sum() >= 2 or (owner[t] >= 0 and rng.random() < 0.3):
            hidden[t] = True
    for _ in range(6):                     # camera dropouts of 1 to 3 s
        s = rng.integers(0, T - 75)
        hidden[s:s + rng.integers(25, 76)] = True
    # occlusion comes in runs: close one-frame holes
    hidden |= np.convolve(hidden, np.ones(5), "same") >= 3
    det[hidden] = np.nan
    false = rng.random(T) < 0.03           # a white boot mistaken for the ball
    det[false] = pos[false, rng.integers(N, size=false.sum())] + rng.normal(0, 0.3, (false.sum(), 2))

    return dict(players=pos, team=team, det=det), dict(ball=ball, poss=poss, hidden=hidden & ~false)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    match, truth = simulate(a.seed)
    np.savez(f"match_{a.seed}.npz", **match)
    np.savez(f"truth_{a.seed}.npz", **truth)
    print(f"wrote match_{a.seed}.npz and truth_{a.seed}.npz")
    print(f"ball missing on {np.isnan(match['det'][:, 0]).mean():.0%} of frames")
