"""Score an answer file.

    python score.py answer_0.npz truth_0.npz

answer_<seed>.npz must hold:
    ball  (T, 2)  your ball position for every frame, metres
    poss  (T,)    your team in possession for every frame, 0 or 1
"""
import sys
import numpy as np

ans, truth = np.load(sys.argv[1]), np.load(sys.argv[2])
err = np.linalg.norm(ans["ball"] - truth["ball"], axis=1)
h = truth["hidden"]
ok = ans["poss"] == truth["poss"]
print(f"ball error, visible frames : median {np.median(err[~h]):5.2f} m")
print(f"ball error, hidden frames  : median {np.median(err[h]):5.2f} m")
print(f"possession, visible frames : {ok[~h].mean():.1%}")
print(f"possession, hidden frames  : {ok[h].mean():.1%}")
