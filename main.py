"""Sliding 15-Puzzle Blitz: fewest moves for every board in the input file.

Exact A* search guided by additive pattern databases.  The tiles are split
into three disjoint groups of five -- (1, 5, 6, 9, 10), (2, 3, 4, 7, 8),
(11, 12, 13, 14, 15) -- and tables.txt holds, for each group, the exact
fewest moves of that group's tiles from every abstract state (the group's
tile positions plus the blank's connected component in the complement of
the group's cells; sliding a group tile costs 1, sliding any other tile
costs 0).  See build_tables.py for how the tables are made.

The sum of the three group values is an admissible, consistent heuristic:
every move moves one tile and is charged to its group, and one move can
drop the sum by at most one (only the moved tile's group value can change,
by at most one; for the other groups the blank merely steps through a
non-group cell, a zero-cost abstract move, so their values are unchanged).
The same tables evaluated on the transposed board (cells (r, c) -> (c, r),
tiles relabelled by the transpose of their goal cells, which fixes the
goal board) give a second admissible, consistent heuristic, and the
search uses the maximum of the two.  A* therefore returns a provably
fewest number of moves: the goal is accepted only when popped from the
frontier, when no shorter solution can exist.

Boards are packed into a 64-bit integer, four bits per cell.  For each
group the entry maintains one combined integer,
    ((packed_positions << 2) + group_table_offset) << 16 | occupancy_mask,
updated incrementally when a tile of the group slides, so a child's
heuristic sums are the parent's plus one table lookup difference per
partition (only the moved tile's group value can change in each).
"""
import base64
import lzma
import os

GROUPS = [(1, 5, 6, 9, 10), (2, 3, 4, 7, 8), (11, 12, 13, 14, 15)]
TRANS_CELL = [(c % 4) * 4 + c // 4 for c in range(16)]
TRANS_TILE = [0] + [TRANS_CELL[t - 1] + 1 for t in range(1, 16)]

_GROUP_OF = [0] * 16
_SHIFT_OF = [0] * 16
for _g, _tiles in enumerate(GROUPS):
    for _i, _t in enumerate(_tiles):
        _GROUP_OF[_t] = _g
        _SHIFT_OF[_t] = 4 * _i
# INFO[tile] = (group, position shift, transposed group, transposed shift)
INFO = [(_GROUP_OF[t], _SHIFT_OF[t],
         _GROUP_OF[TRANS_TILE[t]], _SHIFT_OF[TRANS_TILE[t]])
        for t in range(16)]

# NEIGH_DATA[blank] = tuple of (nb, 4*nb, trans_nb, blank-nb,
# trans_blank-trans_nb, mask_delta, trans_mask_delta) for each cell nb a
# tile can slide from into a blank on `blank`.
NEIGH_DATA = []
for _b in range(16):
    _r, _col = divmod(_b, 4)
    _rows = []
    for _nb in ((_b - 4) if _r > 0 else None,
                (_b + 4) if _r < 3 else None,
                (_b - 1) if _col > 0 else None,
                (_b + 1) if _col < 3 else None):
        if _nb is None:
            continue
        _rows.append((_nb, 4 * _nb, TRANS_CELL[_nb], _b - _nb,
                      TRANS_CELL[_b] - TRANS_CELL[_nb],
                      (1 << _b) - (1 << _nb),
                      (1 << TRANS_CELL[_b]) - (1 << TRANS_CELL[_nb])))
    NEIGH_DATA.append(tuple(_rows))


def _load_tables():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "tables.txt")
    with open(path, "rb") as fh:
        blob = lzma.decompress(base64.b64decode(fh.read()))
    # Three canonical tables of 1<<22 bytes, then the COMP table.
    return blob, blob[3 << 22:]


TABLE, COMP = _load_tables()


def _combined(key, group):
    mask = 0
    kk = key
    for _ in range(5):
        mask |= 1 << (kk & 15)
        kk >>= 4
    return (((key << 2) + (group << 22)) << 16) | mask


def solve(board):
    """Fewest moves for one board: a list of 16 ints, 0 = blank."""
    pos = [0] * 16
    packed = 0
    for cell, tile in enumerate(board):
        pos[tile] = cell
        packed |= tile << (4 * cell)
    blank = pos[0]
    comb = []
    tcomb = []
    for g, tiles in enumerate(GROUPS):
        key = 0
        for i, tile in enumerate(tiles):
            key |= pos[tile] << (4 * i)
        comb.append(_combined(key, g))
    pos2 = [0] * 16
    for t in range(16):
        pos2[TRANS_TILE[t]] = TRANS_CELL[pos[t]]
    for g, tiles in enumerate(GROUPS):
        key = 0
        for i, tile in enumerate(tiles):
            key |= pos2[tile] << (4 * i)
        tcomb.append(_combined(key, g))
    table, comp = TABLE, COMP
    tblank = TRANS_CELL[blank]
    s1 = s2 = 0
    for i in range(3):
        s1 += table[(comb[i] >> 16) | comp[((comb[i] & 0xFFFF) << 4) | blank]]
        s2 += table[(tcomb[i] >> 16)
                    | comp[((tcomb[i] & 0xFFFF) << 4) | tblank]]
    h = s1 if s1 > s2 else s2
    if h == 0:
        return 0
    c0, c1, c2 = comb
    tc0, tc1, tc2 = tcomb
    # Bucket queue (Dial's algorithm): f = g + h is a small integer and
    # never decreases along a path (the heuristic is consistent), so the
    # frontier is kept in stacks keyed by (f, g) and always popped at the
    # smallest f, then the largest g -- preferring larger g among equal f
    # reaches the goal with fewer expansions.  Stack entries are
    # (state, blank, prev_blank, c0, c1, c2, tc0, tc1, tc2, s1, s2).
    buckets = {h << 7 | 127: [(packed, blank, -1, c0, c1, c2,
                                tc0, tc1, tc2, s1, s2)]}
    maxg = {h: 0}  # per f, the largest g with a non-empty stack
    cur_f = h
    inqueue = 1
    closed = set()
    info, ndata, trans = INFO, NEIGH_DATA, TRANS_CELL
    while inqueue:
        g = maxg.get(cur_f, -1)
        if g < 0:
            cur_f += 1
            continue
        stack = buckets.get(cur_f << 7 | (127 - g))
        if not stack:
            maxg[cur_f] = g - 1
            continue
        (state, blank, prev, c0, c1, c2,
         tc0, tc1, tc2, s1, s2) = stack.pop()
        inqueue -= 1
        if state in closed:
            continue
        closed.add(state)
        if cur_f == g:  # heuristic 0: the solved board
            return g
        ng = g + 1
        sh_blank = 4 * blank
        tblank = trans[blank]
        for nb, sh_nb, tnb, d, td, mdelta, tmdelta in ndata[blank]:
            if nb == prev:
                continue  # never slide the same tile straight back
            tile = (state >> sh_nb) & 15
            child = state - (tile << sh_nb) + (tile << sh_blank)
            if child in closed:
                continue
            grp, shift, tgrp, tshift = info[tile]
            delta = (d << (shift + 18)) + mdelta
            if grp == 0:
                nc0, nc1, nc2 = c0 + delta, c1, c2
                ns1 = (s1 - table[(c0 >> 16)
                                  | comp[((c0 & 0xFFFF) << 4) | blank]]
                       + table[(nc0 >> 16)
                               | comp[((nc0 & 0xFFFF) << 4) | nb]])
            elif grp == 1:
                nc0, nc1, nc2 = c0, c1 + delta, c2
                ns1 = (s1 - table[(c1 >> 16)
                                  | comp[((c1 & 0xFFFF) << 4) | blank]]
                       + table[(nc1 >> 16)
                               | comp[((nc1 & 0xFFFF) << 4) | nb]])
            else:
                nc0, nc1, nc2 = c0, c1, c2 + delta
                ns1 = (s1 - table[(c2 >> 16)
                                  | comp[((c2 & 0xFFFF) << 4) | blank]]
                       + table[(nc2 >> 16)
                               | comp[((nc2 & 0xFFFF) << 4) | nb]])
            tdelta = (td << (tshift + 18)) + tmdelta
            if tgrp == 0:
                ntc0, ntc1, ntc2 = tc0 + tdelta, tc1, tc2
                ns2 = (s2 - table[(tc0 >> 16)
                                  | comp[((tc0 & 0xFFFF) << 4) | tblank]]
                       + table[(ntc0 >> 16)
                               | comp[((ntc0 & 0xFFFF) << 4) | tnb]])
            elif tgrp == 1:
                ntc0, ntc1, ntc2 = tc0, tc1 + tdelta, tc2
                ns2 = (s2 - table[(tc1 >> 16)
                                  | comp[((tc1 & 0xFFFF) << 4) | tblank]]
                       + table[(ntc1 >> 16)
                               | comp[((ntc1 & 0xFFFF) << 4) | tnb]])
            else:
                ntc0, ntc1, ntc2 = tc0, tc1, tc2 + tdelta
                ns2 = (s2 - table[(tc2 >> 16)
                                  | comp[((tc2 & 0xFFFF) << 4) | tblank]]
                       + table[(ntc2 >> 16)
                               | comp[((ntc2 & 0xFFFF) << 4) | tnb]])
            nh = ns1 if ns1 > ns2 else ns2
            nf = ng + nh
            key = nf << 7 | (127 - ng)
            stack = buckets.get(key)
            if stack is None:
                buckets[key] = [(child, nb, blank, nc0, nc1, nc2,
                                 ntc0, ntc1, ntc2, ns1, ns2)]
            else:
                stack.append((child, nb, blank, nc0, nc1, nc2,
                              ntc0, ntc1, ntc2, ns1, ns2))
            if ng > maxg.get(nf, -1):
                maxg[nf] = ng
            inqueue += 1
    raise ValueError("unsolvable board")  # the brief promises none


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = os.listdir(in_dir)[0]
    with open(os.path.join(in_dir, name), "rb") as fh:
        nums = list(map(int, fh.read().split()))
    answers = []
    for i in range(0, len(nums), 16):
        answers.append(str(solve(nums[i:i + 16])))
    out_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
    with open(os.path.join(out_dir, out_name), "w", encoding="utf-8") as fh:
        fh.write("\n".join(answers) + "\n")


if __name__ == "__main__":
    main()
