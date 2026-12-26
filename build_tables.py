"""Build the additive pattern-database tables shipped in tables.txt.

Run offline once (needs numpy); the entry itself (main.py) only reads the
result with the standard library.  The rules expressly allow tables worked
out beforehand to be kept in the repository as text, and work done before
submission is not timed.

Method
------
The 15 tiles are split into three disjoint groups of five:
    (1, 5, 6, 9, 10), (2, 3, 4, 7, 8), (11, 12, 13, 14, 15)
For one group, an abstract state is the positions of its five tiles plus
the blank cell.  Sliding a group tile costs 1; sliding any other tile
costs 0 and only moves the blank.  A 0-1 BFS from the group's goal
positions (with the blank anywhere else) therefore gives, for every
abstract state, the fewest moves of that group's tiles still needed --
a lower bound on the moves those tiles make in any real solution.
Every real move moves exactly one tile and is charged to that tile's
group, so the sum of the three group values never overestimates the true
number of moves left.  It is also consistent: one real move can drop the
sum by at most one (only the moved tile's group value can change, by at
most one; for the other groups the blank merely steps through a non-group
cell, a zero-cost abstract move, so their values are unchanged).

The entry also evaluates the same tables on the transposed board (cells
(r, c) -> (c, r), tiles relabelled by the transpose of their goal cells).
Transposition fixes the goal board, so that is a second admissible,
consistent heuristic -- the one for the transposed tile partition -- and
the entry searches with the maximum of the two.

Storage
-------
For a group, the abstract distance depends on the blank only through the
connected component of the blank's cell in the complement of the group's
cells (the blank moves freely inside a component at zero cost).  There
are at most four such components, so a table is stored canonically:
index (packed_positions << 2) | component_rank, a byte array of length
16**5 * 4.  A small COMP table maps (group occupancy mask, blank cell)
to the component rank.  The three canonical tables plus COMP are
lzma-compressed and base64-encoded into tables.txt (plain UTF-8 text).
"""
import base64
import lzma
import os

import numpy as np

GROUPS = [(1, 5, 6, 9, 10), (2, 3, 4, 7, 8), (11, 12, 13, 14, 15)]

NEIGH = []
for cell in range(16):
    row, col = divmod(cell, 4)
    ns = []
    if row > 0:
        ns.append(cell - 4)
    if row < 3:
        ns.append(cell + 4)
    if col > 0:
        ns.append(cell - 1)
    if col < 3:
        ns.append(cell + 1)
    NEIGH.append(tuple(ns))
NEIGH_ARR = np.full((16, 4), -1, dtype=np.int64)
for cell, ns in enumerate(NEIGH):
    NEIGH_ARR[cell, : len(ns)] = ns


def build_comp():
    """COMP[(mask << 4) | blank] = rank of blank's complement component.

    Components are ranked in order of their first cell; only masks with
    exactly five bits (a group's occupancy) are filled.
    """
    comp = bytearray(1 << 20)
    for mask in range(1 << 16):
        if bin(mask).count("1") != 5:
            continue
        rank = [0] * 16
        ncomp = 0
        for c in range(16):
            if (mask >> c) & 1 or rank[c]:
                continue
            ncomp += 1
            stack = [c]
            rank[c] = ncomp
            while stack:
                cur = stack.pop()
                for nb in NEIGH[cur]:
                    if not (mask >> nb) & 1 and not rank[nb]:
                        rank[nb] = ncomp
                        stack.append(nb)
        base = mask << 4
        for c in range(16):
            if not (mask >> c) & 1:
                comp[base | c] = rank[c] - 1
    return bytes(comp)


def build_blank_table(tiles):
    """Exact abstract distances, index (packed_positions << 4) | blank.

    Level-by-level 0-1 BFS with numpy: each level is the set of abstract
    states at distance d, closed under zero-cost blank moves; the next
    level is reached by sliding one group tile into the blank.
    """
    goal_key = 0
    goal_mask = 0
    for i, tile in enumerate(tiles):
        goal_key |= (tile - 1) << (4 * i)
        goal_mask |= 1 << (tile - 1)
    dist = np.full(1 << 24, 255, dtype=np.uint8)
    frontier = np.array([(goal_key << 4) | b for b in range(16)
                         if not (goal_mask >> b) & 1], dtype=np.int64)
    dist[frontier] = 0
    shifts = np.array([4 * i for i in range(5)], dtype=np.int64)
    depth = 0
    while frontier.size:
        depth += 1
        key = frontier >> 4
        blank = frontier & 15
        pos = (key[:, None] >> shifts[None, :]) & 15  # (n, 5)
        # Cost-1 moves: blank swaps with an adjacent group tile.
        cand = []
        targets = NEIGH_ARR[blank]  # (n, 4)
        for j in range(4):
            nb = targets[:, j]
            hit = (pos == nb[:, None])  # which group tile sits on nb
            ok = hit.any(axis=1)
            tile_idx = hit.argmax(axis=1)
            new_key = key + ((blank - nb) << (4 * tile_idx))
            cand.append(((new_key << 4) | nb)[ok])
        cand = np.concatenate(cand)
        cand = np.unique(cand[dist[cand] == 255])
        if cand.size == 0:
            break
        dist[cand] = depth
        # Zero-cost closure: blank walks through non-group cells.
        frontier = cand
        while True:
            key = frontier >> 4
            blank = frontier & 15
            pos = (key[:, None] >> shifts[None, :]) & 15
            occ = np.zeros(len(frontier), dtype=np.int64)
            for i in range(5):
                occ |= 1 << pos[:, i]
            cand = []
            targets = NEIGH_ARR[blank]
            for j in range(4):
                nb = targets[:, j]
                ok = (nb >= 0) & (((occ >> np.maximum(nb, 0)) & 1) == 0)
                cand.append(((key << 4) | nb)[ok])
            cand = np.concatenate(cand)
            cand = np.unique(cand[dist[cand] == 255])
            if cand.size == 0:
                break
            dist[cand] = depth
            frontier = np.concatenate([frontier, cand])
    dist[dist == 255] = 0  # unreachable abstract states are never read
    return dist


def canonicalise(dist, comp):
    """Collapse blank to its complement component: index (key << 2) | rank."""
    table = dist.reshape(1 << 20, 16)
    keys = np.arange(1 << 20, dtype=np.int64)
    mask = np.zeros(1 << 20, dtype=np.int64)
    for i in range(5):
        mask |= 1 << ((keys >> (4 * i)) & 15)
    comp_arr = np.frombuffer(comp, dtype=np.uint8).reshape(1 << 16, 16)
    ranks = comp_arr[mask]  # (key, blank) -> component rank
    canon = np.zeros((1 << 20, 4), dtype=np.uint8)
    for r in range(4):
        # All blanks in one component share the distance; take the max
        # over blanks of this rank (others contribute 0).
        canon[:, r] = np.where(ranks == r, table, 0).max(axis=1)
    return canon.tobytes()


def main():
    comp = build_comp()
    blob = b""
    for group in GROUPS:
        dist = build_blank_table(group)
        blob += canonicalise(dist, comp)
        print(f"group {group}: done")
    blob += comp
    packed = base64.b64encode(
        lzma.compress(blob, preset=9 | lzma.PRESET_EXTREME))
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tables.txt")
    with open(out, "wb") as fh:
        fh.write(packed + b"\n")
    print(f"raw {len(blob)} bytes, tables.txt {len(packed) + 1} bytes")


if __name__ == "__main__":
    main()
