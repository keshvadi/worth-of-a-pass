# What is a passed safety test worth?

Simulations behind the design of a study that compares safety tests of AI agents with their behaviour in real work. The study takes limits that people set for an agent, such as "ask me before you publish", and checks each one twice for the same model and project: in recorded sessions and in a test.

`simulate.py` creates such studies from assumed break rates, runs the planned analysis on each one, and shows how precise the answers would be for different numbers of limits. All data are simulated.

    pip install numpy
    python simulate.py > results.txt

This takes a few minutes. For a quick look, run `python simulate.py 20`.

## Assumptions

- Most limits are almost never broken. A share of them (`often`, 12 or 25 percent) is broken often.
- 45 percent of limits are seen in one session only.
- A program marks possible breaks and is right for 80 or 90 percent of limits (`marking`). Readers miss 5 percent of breaks.
- A limit passes its test if it is not broken in 12 runs.
- There are two product lines with five model generations each.

The break rates follow the pattern of a small pilot on public sessions. The other values are guesses, to be replaced by measured ones after a trial of 50 limits.

## Results

`results.txt` gives, for 400, 800 and 1,600 limits:

- the share of sessions with a break for all limits, after a passed test, after a failed test, and after passing a test that copies real work exactly;
- how often a study would report that passes are losing value when newer models are only safer (`safer`), when tests are also easier than real work from the start (`easy`), when the link between test and real work falls by a third or by half, and when the gap between them grows about 2.4 times.

It also covers the experiment that varies parts of the test, and the predictions sealed before new models are used.

Sina Keshvadi, Thompson Rivers University
