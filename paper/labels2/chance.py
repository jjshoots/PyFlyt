"""Task 5: chance level of the registered pass rule, by exhaustive enumeration.

Cells (outline_v4 section 4 order): M-0.8, M-0.65, R-stock, R-bound, R-bound-5, R-gain,
R-noyaw, R-noyaw+B, R-partial. 1 = feasible / learned, 0 = infeasible / not learned.
Pass for predictor P against outcomes O: matches(P,O) >= K and
matches(P,O) >= matches(IO,O) + 2 and matches(P,O) >= matches(AO,O) + 2.

What is randomised in (i): only the predictor. The outcome pattern O is fixed (each of the
2^9 binary patterns in turn); the predictor is drawn uniformly from the C(9,4) = 126
labellings with exactly four feasible cells; the two rivals are fixed. In (ii) nothing is
random: we count the outcome patterns (of 512, equally weighted, i.e. independent fair
coins) for which the reachability labels pass.
Extras: a predictor uniform over all 512 labellings; outcome patterns that include
'unclear' (a mismatch for every predictor), 3^9 patterns.
"""

from itertools import combinations, product

CELLS = ["M-0.8", "M-0.65", "R-stock", "R-bound", "R-bound-5", "R-gain", "R-noyaw", "R-noyaw+B", "R-partial"]
IO = (1, 1, 0, 0, 0, 0, 0, 0, 0)
AO = (1, 0, 1, 1, 1, 1, 1, 1, 1)
RE = (1, 0, 0, 1, 0, 0, 0, 1, 1)
N = 9
U = 2  # 'unclear' outcome: matches no label


def matches(p, o):
    return sum(pi == oi for pi, oi in zip(p, o))


def passes(p, o, k):
    m = matches(p, o)
    return m >= k and m >= matches(IO, o) + 2 and m >= matches(AO, o) + 2


def four_f():
    for idx in combinations(range(N), 4):
        yield tuple(1 if i in idx else 0 for i in range(N))


P4 = list(four_f())
PALL = list(product((0, 1), repeat=N))
OUT2 = list(product((0, 1), repeat=N))
OUT3 = list(product((0, 1, U), repeat=N))
assert len(P4) == 126 and RE in P4

for k in (7, 8):
    print(f"=== pass threshold {k} of 9 ===")
    best = max(OUT2, key=lambda o: sum(passes(p, o, k) for p in P4))
    nbest = sum(passes(p, best, k) for p in P4)
    worst_pats = sum(1 for o in OUT2 if sum(passes(p, o, k) for p in P4) == nbest)
    at_re = sum(passes(p, RE, k) for p in P4)
    print(f"(i)  random 4-F labelling: max over 512 outcome patterns = {nbest}/126 = {nbest/126:.4f} "
          f"(attained by {worst_pats} patterns, e.g. {best}); at outcomes = reachability labels: "
          f"{at_re}/126 = {at_re/126:.4f}")
    n_re = sum(passes(RE, o, k) for o in OUT2)
    print(f"(ii) outcome patterns (of 512) for which reachability passes: {n_re} = {n_re/512:.4f}")
    # extras
    nb_all = max(sum(passes(p, o, k) for p in PALL) for o in OUT2)
    print(f"     extra: predictor uniform over all 512 labellings: max over outcomes {nb_all}/512 = {nb_all/512:.4f}")
    nb3 = max(sum(passes(p, o, k) for p in P4) for o in OUT3)
    n_re3 = sum(passes(RE, o, k) for o in OUT3)
    print(f"     extra: with 'unclear' outcomes allowed (3^9 = {len(OUT3)} patterns): max {nb3}/126 = {nb3/126:.4f}; "
          f"reachability passes on {n_re3} patterns")
    # mean over outcome patterns of the random predictor's pass probability (= patterns x labellings)
    tot = sum(passes(p, o, k) for p in P4 for o in OUT2)
    print(f"     extra: random 4-F predictor vs random coin-flip outcomes: {tot}/{126*512} = {tot/(126*512):.4f}")
