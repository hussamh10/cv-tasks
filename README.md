# cv-tasks

## Learn first

1. Karpathy, [building micrograd](https://karpathy.ai/zero-to-hero.html). Type the code yourself as you watch.
2. Optional: 3Blue1Brown, [Neural Networks](https://www.3blue1brown.com/topics/neural-networks), chapters 1 and 2.

Read after task 1:

- Karpathy, [A Recipe for Training Neural Networks](https://karpathy.github.io/2019/04/25/recipe/).
- [TrackNet](https://arxiv.org/abs/1907.03698), sections 1 to 3: a real ball detector.

## Task 1: ball detector

`task1-ball-detector/starter.py`

1. Make fake images: green noise with one white dot.
2. Train a small network to find the dot.
3. Turn on one difficulty at a time: `boots`, `blur`, `hide`, `shift`, a new `grass` colour on the test set only. Write down the hit rate for each.

## Task 2: the hidden ball

`task2-hidden-ball/`

    python simulate.py --seed 0
    python score.py answer_0.npz truth_0.npz

A toy match: 10 players, a ball that is dribbled and passed. You get the player positions and a ball detector that is often missing and sometimes wrong. For every frame, give the ball position and the team in possession.

Before you write code, answer in writing:

1. The ball is hidden for 2 seconds and reappears near another player. What happened in between?
2. One frame has a detection 30 m from the frames around it. Do you trust it?
3. The ball rolls past an opponent. Does possession change?

You may use any tool to write the code. The answers to these questions must be yours.
