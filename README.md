# Sliding 15-Puzzle Blitz: Fastest Solver

[![make.fun bounty](https://make.fun/badge/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012.svg)](https://make.fun/bounty/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012)
[![rank](https://make.fun/badge/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012/tongsang199712-cyber/makefun-15911012/rank.svg)](https://make.fun/bounty/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012)
[![reward](https://make.fun/badge/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012/tongsang199712-cyber/makefun-15911012/reward.svg)](https://make.fun/bounty/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012)

Exact solver for the 4x4 sliding puzzle: for each board in the input file
it writes the fewest number of moves that solves it, proven optimal by
A* search with an admissible, consistent heuristic.

## Method

- **Additive pattern databases.** The tiles are split into three disjoint
  groups of five: `(1, 5, 6, 9, 10)`, `(2, 3, 4, 7, 8)`,
  `(11, 12, 13, 14, 15)`. For each group, a precomputed table gives the
  exact fewest moves of that group's tiles from every abstract state
  (the group's tile positions plus the blank's connected component in the
  complement of the group's cells; sliding a group tile costs 1, sliding
  any other tile costs 0). The sum of the three group values never
  overestimates the true number of moves left, because every move moves
  exactly one tile and is charged to its group.
- **Transpose twin.** The same tables evaluated on the transposed board
  (cells `(r, c) -> (c, r)`, tiles relabelled by the transpose of their
  goal cells, which fixes the goal board) give a second admissible,
  consistent heuristic. The search uses the maximum of the two.
- **Bucket-queue A\*.** `f = g + h` is a small integer and never decreases
  along a path, so the frontier is kept in stacks keyed by `(f, g)` and
  popped at the smallest `f`, then the largest `g`. Boards are packed
  into 64-bit integers and each group's table key is maintained
  incrementally, so a child's heuristic is the parent's plus one table
  lookup difference per partition.

## Files

- `main.py` -- the entry; standard library only. Reads the one file in
  `$MAKEFUN_INPUT_DIR` (default `/input`) and writes the answers, one per
  line, to the matching `.out` file in `$MAKEFUN_OUTPUT_DIR`
  (default `/output`).
- `tables.txt` -- the three pattern-database tables plus the component
  table, lzma-compressed and base64-encoded (plain UTF-8 text).
- `build_tables.py` -- offline builder that regenerates `tables.txt`
  from scratch (needs numpy; not run by the entry).

## Local timings

On the public practice files (10-13 boards each, Python 3.12, this
machine): about 0.50-0.58 s per file including interpreter start and
table loading, 0.80 s for the longest practice file.
