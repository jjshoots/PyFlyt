# Performance

This page gives the speed of PyFlyt on one computer, headless.
The numbers depend on the computer. Use them as an order of magnitude.

| What runs | One step is | Steps per second | Simulated seconds per second |
| --- | --- | --- | --- |
| An Aviary with 1 quadrotor (`QUADX_CF2X`) | 1 control step, 1/120 s | about 11,000 | about 94 |
| An Aviary with 16 quadrotors | 1 control step, 1/120 s | about 770 | about 6 |
| One vehicle of each other type: quadplane, airship, fixed-wing, rocket | 1 control step, 1/120 s | about 7,000 to 12,000 | about 60 to 98 |
| `PyFlyt/QuadX-Hover-v5`, random actions | 1 agent step, 1/40 s | about 2,100 | about 53 |
| `MAQuadXHoverEnv`, 4 agents, random actions | 1 agent step of all agents, 1/40 s | about 740 | about 18 |

The physics step is 1/240 s, the default `physics_hz` of an `AviaryConfig`.
Each row uses the default Config and one process.
The computer was an Apple M-series computer with macOS on arm64 and Python 3.12. Other programs ran at the same time.
This page has no figure for Linux on x86 and no comparison with PyFlyt 1.0.

## Measure on your computer

The benchmark script `tools/benchmark.py` is in the [repository](https://github.com/jjshoots/PyFlyt/tree/v2), not in the pip package.
Run this command in a clone of the repository:

```sh
uv run python tools/benchmark.py
```

The script runs each row 5 times and gives the median.
`--only gym` runs only the rows with `gym` in the name.
`--json FILE` saves the results, and `--compare FILE` compares a new run with them.
