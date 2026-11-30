"""Score an answer file.

    python score.py answer_J03WMX.npz truth_J03WMX.npz

The answer file must hold, for every frame:
    ball  (T, 2)  ball position on the ground, metres
    poss  (T,)    0 home has the ball, 1 away has it, 2 ball out of play
"""
import sys
import numpy as np

ans, truth = np.load(sys.argv[1]), np.load(sys.argv[2])
h, live = truth["hidden"], truth["poss"] < 2
err = np.linalg.norm(ans["ball"] - truth["ball"][:, :2], axis=1)
ok = ans["poss"] == truth["poss"]
print(f"ball error, visible frames     : median {np.median(err[~h & live]):5.2f} m")
print(f"ball error, hidden live frames : median {np.median(err[h & live]):5.2f} m")
print(f"possession, visible frames     : {ok[~h].mean():.1%}")
print(f"possession, hidden frames      : {ok[h].mean():.1%}")
