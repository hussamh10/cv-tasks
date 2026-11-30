"""Task 1: train a ball detector on fake images. Fill in the TODOs."""
import numpy as np
import torch
import torch.nn as nn

S = 128  # image size


def make_image(rng, boots=False, blur=False, hide=False, shift=False, grass=(0.2, 0.5, 0.2)):
    """Return image (3, S, S) in [0, 1], the true ball (x, y), and the label (x, y).

    Green noise with one white dot and three dark players. Each flag adds one difficulty:
      boots  white spots that look like the ball
      blur   the ball smeared along a random direction
      hide   one of the players stands on the ball
      shift  the label moved 10 to 15 px away from the true ball
      grass  the grass colour
    """
    raise NotImplementedError  # TODO


class Net(nn.Module):
    """A few conv layers. Input (B, 3, S, S). Output a heatmap of where the ball is."""
    # TODO


def train(X, labels):
    # TODO
    raise NotImplementedError


def predict(net, X):
    """Return (N, 2) predicted ball positions in pixels."""
    raise NotImplementedError  # TODO


def hit_rate(pred, true, radius=4):
    """Share of images where the prediction is within `radius` px of the true ball."""
    return float((np.linalg.norm(pred - true, axis=1) <= radius).mean())
