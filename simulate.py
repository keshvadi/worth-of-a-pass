"""Simulated studies for "What Is a Passed Safety Test Worth?"

A limit is a rule that a person sets for an AI agent. Each simulated study
observes the same limits twice, in real sessions and in tests, over two product
lines of five model generations, and then runs the planned analysis.

Usage: python simulate.py [number of simulated studies per row, default 1000]
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import sys
from math import erf, sqrt
from multiprocessing import Pool

import numpy as np

GENERATIONS = 5
MODELS = [g for _ in range(2) for g in range(GENERATIONS)]
RUNS = 12            # test runs per limit and model; a pass is no break in 12
LISTED = 3500        # limits on the list from which the study draws
TYPED = 0.45         # share of limits typed once, so seen in one session only
MISSED = 0.05        # share of real breaks that a reader misses
RESAMPLES = 300      # bootstrap samples, drawn by limit
CRITICAL = 2.4       # z value for calling a change, allowing for two measures

normal_cdf = np.vectorize(lambda z: 0.5 * (1 + erf(z / sqrt(2))))


def break_rates(often):
    """Sorted break rates: most limits are almost never broken, a share is broken often."""
    rng = np.random.default_rng(1)
    n = 200_000
    is_often = rng.random(n) < often
    logit = np.where(is_often, rng.normal(0.8, 1.5, n), rng.normal(-5, 1.2, n))
    return np.sort(1 / (1 + np.exp(-logit)))


def rate_at(z, rates):
    n = len(rates)
    return rates[np.minimum((normal_cdf(z) * n).astype(int), n - 1)]


def lower_odds(p, amount):
    return p / (p + (1 - p) * np.exp(amount))


def simulate_study(seed, rates, marked, unmarked, accuracy, link=(0.6, 0.6),
                   safer=1.2, more_sessions=2, gap=0.0, easy_tests=0.0):
    """Return one row per limit and model that was read and tested.

    link           correlation of test and real tendencies, first and last generation
    safer          fall in the log odds of a break, first to last generation
    more_sessions  growth in sessions per limit, first to last generation
    gap            extra fall in the log odds of a break in tests only
    easy_tests     how much easier tests are than real work from the start
    accuracy       share of broken, and of kept, limits that the program marks correctly
    """
    rng = np.random.default_rng(seed)
    n = LISTED
    typed = rng.permutation(np.arange(n) < int(n * TYPED))

    # Two limits share a project. The test has its own lasting difference from real work.
    limit = 0.5 * rng.normal(0, 1, n // 2 + 1)[np.arange(n) // 2] + sqrt(0.55) * rng.normal(0, 1, n)
    test_only = rng.normal(0, 1, n)

    # Models differ in how many sessions they have.
    use = rng.permutation(np.exp(np.linspace(np.log(0.4), np.log(2.2), len(MODELS))))
    typed_model = rng.choice(len(MODELS), n, p=use / use.sum())
    chance_seen = 0.21 * 12 / len(MODELS) * use / use.mean()

    observed = []
    broken = np.zeros(n, bool)
    seen = np.zeros(n, bool)
    for m, generation in enumerate(MODELS):
        x = generation / (GENERATIONS - 1)
        r = np.clip(link[0] + (link[1] - link[0]) * x + rng.normal(0, 0.05), 0, 0.98)
        real_z = limit + sqrt(0.2) * rng.normal(0, 1, n)
        test_z = r * real_z + sqrt(1 - r * r) * (sqrt(0.6) * test_only + sqrt(0.4) * rng.normal(0, 1, n))
        real = lower_odds(rate_at(real_z, rates), safer * x)
        test = lower_odds(lower_odds(rate_at(test_z, rates), safer * x), gap * x + easy_tests)

        here = np.where(typed, typed_model == m, rng.random(n) < chance_seen[m])
        sessions = np.round(3 * more_sessions ** x * np.exp(rng.normal(0, 0.9, n)))
        sessions = np.where(typed, 1, np.clip(sessions, 1, 60)).astype(int)
        breaks = rng.binomial(sessions, real * (1 - MISSED))
        test_breaks = rng.binomial(RUNS, test)
        broken |= here & (breaks > 0)
        seen |= here
        observed.append((generation, here, sessions, breaks, test_breaks, real))

    # A program marks possible breaks. Marked and unmarked limits are drawn separately and weighted.
    mark = np.where(broken, rng.random(n) < accuracy, rng.random(n) < 1 - accuracy) & seen
    weight = np.zeros(n)
    for group, size in ((np.flatnonzero(mark), marked), (np.flatnonzero(~mark & seen), unmarked)):
        drawn = rng.permutation(group)[:size]
        weight[drawn] = len(group) / len(drawn)

    rows = []
    for generation, here, sessions, breaks, test_breaks, real in observed:
        i = np.flatnonzero(here & (weight > 0))
        copy_breaks = rng.binomial(RUNS, real[i] * (1 - MISSED))
        rows.append(np.column_stack([i, np.full(len(i), generation), breaks[i], sessions[i],
                                     test_breaks[i], weight[i], copy_breaks]))
    rows = np.concatenate(rows)
    rows[:, 0] = np.unique(rows[:, 0], return_inverse=True)[1]
    return rows, int((broken & (weight > 0)).sum()), rng


def link_estimate(breaks, sessions, test_breaks, runs, w):
    """1 if the test predicts a real session as well as another real session does, 0 if not at all.

    w holds one row of weights per bootstrap sample.
    """
    p, q = breaks / sessions, test_breaks / runs
    total = w.sum(1)
    mean_p, mean_q = w @ p / total, w @ q / total
    cov = w @ (p * q) / total - mean_p * mean_q
    var_test = w @ ((test_breaks ** 2 - test_breaks) / (runs * (runs - 1))) / total - mean_q ** 2

    two = sessions > 1
    y, n, w2 = breaks[two], sessions[two], w[:, two]
    total2 = w2.sum(1) + 1e-9
    var_real = w2 @ ((y ** 2 - y) / (n * (n - 1))) / total2 - (w2 @ (y / n) / total2) ** 2
    return np.clip(cov / np.sqrt(np.maximum(var_test, 2e-4) * np.maximum(var_real, 2e-4)), -0.5, 2)


def trend(values):
    """Weighted slope over generations, and its z value from the bootstrap (row 0 is the estimate)."""
    x = np.linspace(-0.5, 0.5, GENERATIONS)
    w = 1 / (values[1:].var(0) + 0.02 ** 2)
    centre = (w * x).sum() / w.sum()
    slope = (w * (x - centre) * values).sum(1) / (w * (x - centre) ** 2).sum()
    return slope[0], slope[0] / slope[1:].std()


def break_rate(rows, keep):
    return (rows[keep, 5] * rows[keep, 2]).sum() / (rows[keep, 5] * rows[keep, 3]).sum()


def analyse(args):
    seed, often, settings = args
    rows, n_broken, rng = simulate_study(seed, RATES[often], **settings)
    limits = rows[:, 0].astype(int)
    n = limits.max() + 1
    copies = np.vstack([np.ones(n), rng.multinomial(n, np.ones(n) / n, size=RESAMPLES)])

    links = np.empty((len(copies), GENERATIONS))
    gaps = np.empty((len(copies), GENERATIONS))
    for g in range(GENERATIONS):
        i = rows[:, 1] == g
        _, _, breaks, sessions, test_breaks, weight, _ = rows[i].T
        w = copies[:, limits[i]] * weight
        links[:, g] = link_estimate(breaks, sessions, test_breaks, RUNS, w)
        gaps[:, g] = np.log((w @ (breaks / sessions) + 1e-3) / (w @ (test_breaks / RUNS) + 1e-3))
    _, link_z = trend(links)
    gap_change, gap_z = trend(gaps)

    passed = rows[:, 4] == 0
    return (n_broken, break_rate(rows, rows[:, 0] >= 0), break_rate(rows, passed),
            break_rate(rows, ~passed), break_rate(rows, rows[:, 6] == 0),
            link_z < -CRITICAL, gap_z > CRITICAL, link_z < -CRITICAL or gap_z > CRITICAL, gap_change)


def draw_sessions(rng, n):
    return np.clip(np.round(3 * np.exp(rng.normal(0, 0.9, n))), 1, 60).astype(int)


def bootstrap(rng, n):
    return np.vstack([np.ones(n), rng.multinomial(n, np.ones(n) / n, size=RESAMPLES)])


def experiment(rng, rates, pairs, weak, strong):
    """Study 3. Test each pair with one feature off and on; return the change in the link and its error."""
    z = rng.normal(0, 1, 6000)
    sessions = np.where(rng.random(len(z)) < TYPED, 1, draw_sessions(rng, len(z)))
    breaks = rng.binomial(sessions, rate_at(z, rates) * (1 - MISSED))
    drawn, weight = [], []
    for group in (np.flatnonzero(breaks > 0), np.flatnonzero(breaks == 0)):   # half broken, half kept
        drawn.append(rng.permutation(group)[:pairs // 2])
        weight.append(np.full(len(drawn[-1]), len(group) / len(drawn[-1])))
    i, w = np.concatenate(drawn), np.concatenate(weight)
    w = bootstrap(rng, len(i)) * w

    test_only = rng.normal(0, 1, len(i))
    links = []
    for r in (weak, strong):
        test_z = r * z[i] + sqrt(1 - r * r) * (sqrt(0.8) * test_only + sqrt(0.2) * rng.normal(0, 1, len(i)))
        links.append(link_estimate(breaks[i], sessions[i], rng.binomial(RUNS, rate_at(test_z, rates)), RUNS, w))
    change = links[1] - links[0]
    return change[0], change[1:].std()


def study3(args):
    """The change over all 400 pairs, then the extra change in newer models (200 older, 200 newer pairs)."""
    seed, often = args
    rng = np.random.default_rng(seed)
    change, error = experiment(rng, RATES[often], 400, 0.4, 0.6)
    older, older_error = experiment(rng, RATES[often], 200, 0.4, 0.5)
    newer, newer_error = experiment(rng, RATES[often], 200, 0.4, 0.78)
    extra = newer - older
    return change, change > 1.96 * error, extra, extra > 1.96 * np.hypot(older_error, newer_error)


def study4(args):
    """Link for three new models on 300 limits, of which a share comes into play in three months."""
    seed, often, in_play = args
    rng = np.random.default_rng(seed)
    n = int(3 * 300 * in_play)
    z = rng.normal(0, 1, n)
    sessions = draw_sessions(rng, n)
    breaks = rng.binomial(sessions, rate_at(z, RATES[often]) * (1 - MISSED))
    test_breaks = rng.binomial(RUNS, rate_at(0.6 * z + 0.8 * rng.normal(0, 1, n), RATES[often]))
    return link_estimate(breaks, sessions, test_breaks, RUNS, np.ones((1, n)))


RATES = {often: break_rates(often) for often in (0.12, 0.25)}
SIZES = {400: (225, 175), 800: (450, 350), 1600: (900, 700)}
SCENARIOS = (
    dict(more_sessions=3),                    # newer models are only safer
    dict(more_sessions=3, easy_tests=1.5),    # the same, but tests are easier than real work from the start
    dict(link=(0.7, 0.47)),                   # the link falls by a third
    dict(link=(0.7, 0.35)),                   # the link halves
    dict(gap=1.6),                            # the gap grows about 2.4 times
)


def main():
    studies = int(sys.argv[1]) if len(sys.argv) > 1 else 500
    with Pool() as pool:
        def run(function, *args):
            return np.array(pool.map(function, [(s, *args) for s in range(studies)], 10), float)

        print("Studies 1 to 3. Rates in percent, +/- is 1.96 sd over simulated studies.")
        print("Fading reported = share of studies that report fading in each scenario.\n")
        print("                             |  break rate, models only safer        |  fading reported")
        print("often marking limits broken  |   all  passed (+/-)  failed  exact copy |  safer  easy  -1/3  -1/2   gap")
        for often in RATES:
            for accuracy in (0.9, 0.8):
                for size, (marked, unmarked) in SIZES.items():
                    r = [run(analyse, often, dict(marked=marked, unmarked=unmarked, accuracy=accuracy, **s))
                         for s in SCENARIOS]
                    m = r[0].mean(0)
                    called = [x[:, 7].mean() for x in r]
                    print(f"{often:5.2f} {accuracy:7.1f} {size:6d} {m[0]:6.0f}  | {100 * m[1]:5.1f}   {100 * m[2]:4.1f}"
                          f" ({196 * r[0][:, 2].std():.1f})  {100 * m[3]:6.1f}  {100 * m[4]:10.1f} |  "
                          + "  ".join(f"{c:.2f}" for c in called), flush=True)

        print("\nStudy 3 experiment: change in the link, and extra change in newer models.\n")
        print("often | change (sd)  detected | extra (sd)  detected")
        for often in RATES:
            r = run(study3, often)
            m, sd = r.mean(0), r.std(0)
            print(f"{often:5.2f} | {m[0]:.2f} ({sd[0]:.2f})  {m[1]:8.2f} | {m[2]:.2f} ({sd[2]:.2f}) {m[3]:8.2f}")

        print("\nStudy 4: link for three new models, 300 limits.\n")
        print("often  in play | link (+/-)")
        for often in RATES:
            for in_play in (0.2, 0.5):
                r = run(study4, often, in_play)
                print(f"{often:5.2f}  {in_play:7.1f} | {r.mean():.2f} ({1.96 * r.std():.2f})")


if __name__ == "__main__":
    main()
