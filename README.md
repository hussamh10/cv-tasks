# cv-tasks

## Learn first

No code. Do these in the browser, in order. Write one sentence for each question.

1. [Teachable Machine](https://teachablemachine.withgoogle.com/train/image). Make two classes: photos of a ball, and photos without a ball. Train it. Then show it a white cup.
   What did it learn?
2. [TensorFlow Playground](https://playground.tensorflow.org/). Pick the spiral data and press play. Then set the learning rate to 10. Then remove all hidden layers.
   What changed each time?
3. [CNN Explainer](https://poloclub.github.io/cnn-explainer/). Click a filter in the first layer.
   Which part of the image does it light up?

Then, before task 1: PyTorch, [Learn the Basics](https://pytorch.org/tutorials/beginner/basics/intro.html). Run every cell yourself.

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

    python prepare.py --match J03WMX
    python score.py answer_J03WMX.npz truth_J03WMX.npz

A real Bundesliga match: 1. FC Köln vs FC Bayern München, from the DFL open dataset. You get every player's position in every frame and a ball detector that is missing on about half the frames and sometimes wrong. For every frame, give the ball position and who has the ball: home, away, or out of play.

Before you write code, answer in writing:

1. The ball is missing for 2 seconds and reappears near another player. What happened in between?
2. The ball is missing for 20 seconds. Is it out of play? How else could you tell?
3. One frame has a detection 30 m from the frames around it. Do you trust it?
4. The ball rolls past an opponent. Does possession change?

You may use any tool to write the code. The answers to these questions must be yours.

Develop on J03WMX. Test on another match: J03WN1, J03WOH, J03WOY, J03WPY, J03WQQ, or J03WR9.
