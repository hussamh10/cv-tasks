# cv-tasks

## Learn first

Watch in order.

1. **What is training?** [CGP Grey, AI Doesn't Know Anything. It Just Passes Tests.](https://www.youtube.com/watch?v=R9OHn5ZF4Uo) (9 min)
2. **Why does it need examples?** [Fei-Fei Li, How we're teaching computers to understand pictures](https://www.ted.com/talks/fei_fei_li_how_we_re_teaching_computers_to_understand_pictures) (18 min)
3. **What does the network see?** [Welch Labs, The moment we stopped understanding AI](https://www.youtube.com/watch?v=UZDiGooFs54) (18 min)
4. **What does it unlock in football?** [Roboflow, Football AI Tutorial](https://www.youtube.com/watch?v=aBVGKoNZQUw) (first 5 min)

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
