# Blast Radius — which tests does this change need?

My submission for the **Blast Radius** track of Buildathon Ohio.

Running the whole test suite on every commit is safe but slow. The task: given a diff against [sqlglot](https://github.com/tobymao/sqlglot) at a pinned commit, choose which tests to run and split them across up to 8 workers.

## Scoring

Lower is better. Each commit costs the busiest worker's seconds plus 2 s per worker; leaving out a failing test adds 300 s; the program's own CPU time counts too. Full rules: [SCORING.md](SCORING.md).

## Approach

1. **At image build time** a coverage, symbol, fixture and import map of sqlglot is prepared (`build_map.py`, `coverage_map.bin`), along with baseline results (`build_baselines.py`).
2. **At run time** each patch is parsed, the old and new syntax trees are compared, and changes with no runtime effect are ignored (`selector.py`).
3. **Selection** maps what actually changed to the tests that reach it. For some expensive groups of tests it checks the behaviour against the build-time baseline.
4. **Scheduling** puts the longest tests first on the least loaded worker, refines the split with swaps and picks the worker count with the lowest total cost (`pack_workers`).

## Run it

Needs Docker, `make` and Python 3.9+.

```sh
make sample   # build, run on the 30 sample commits under the scorer's limits, score
make check    # check the output format only
```

## Files

| File | Purpose |
| --- | --- |
| `selector.py` | Patch analysis, test selection, scheduling |
| `build_map.py` | Builds the coverage map |
| `build_baselines.py` | Precomputes baselines during the Docker build |
| `score.py`, `SCORING.md`, `sample/` | Provided by the organisers |

## About

The code was written together with AI coding agents. The task statement and the scoring kit belong to the track organisers.
