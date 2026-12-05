"""
The partner-side PROFILE of a motif: how well defined is the sequence its partners bind with?

Added 2026-12-04 (viz_int motif-logic review; viz_int MEMORY.md decisions of 2026-12-03 and 2026-12-04).

Profile
  A PIECE = the motif's elements whose partner stretches overlap (same partner, overlapping residue intervals).
  Per partner and piece, one ROW: the partner residues the engine mapped to the piece's bait positions, first..last,
  MAIN SITE only (mapped residues more than SITE_GAP apart are separate sites; the site with the most mapped residues
  is kept, the first one on ties). Every residue of the partner touching a motif bait position marks the bait
  positions it touches (its contacts).
  Rows are aligned progressively (most contacts first) with an anchored Gotoh aligner: residues touching the same bait
  position are drawn into one column (bonus W_ANCHOR; contacts on both sides but disjoint: ANCHOR_MISS), the rest by
  BLOSUM62 against the column, affine gaps (GAP_OPEN, GAP_EXT), free end gaps. Each row after the first is tried
  N->C and C->N and keeps the better score (flagged `reversed`); REFINE leave-one-out rounds.

Score (0-1)
  Per column with n >= 2 residues: bits = max(0, H_bg - H - e(n)) x occupancy, where H = the column's letter entropy,
  H_bg = the entropy of the BLOSUM62 background, e(n) = the expected entropy deficit of n background letters (small-
  sample correction, Monte Carlo with a fixed seed), occupancy = n / rows of the piece.
  score = sum of bits / sum of occupancies (= corrected bits per filled column) / H_bg.
  Every partner counts once (paralogs too; a one-family motif is flagged by scrims.paralogs, not down-weighted).

Verdict
  N_SCRAMBLED scrambled versions: each partner's letters shuffled within its own row, every piece re-aligned and
  re-scored the same way; p = (1 + #scrambled >= real) / (1 + N_SCRAMBLED). `clear` = Benjamini-Hochberg at Q_CLEAR
  across ALL motifs of the run (mark_clear) -- a single screen here; the whole census for a proteome.
  The BAR (2026-12-04, user: show the random background "B"): `scrambled_top` keeps the highest scrambled scores
  (enough for any BH threshold <= Q_CLEAR); mark_clear sets `bar` = the score a motif had to exceed to be clear in this
  run: with threshold t, clear <=> #scrambled >= score <= K = floor(t (1 + N) - 1), so bar = the (K+1)-th highest
  scrambled score and "score > bar" <=> clear (proteome 0.13: t = 0.0297 = 3/101 -> the 3rd-highest). None when no
  motif of the run is clear. The strict ">" holds at full precision; score and bar are stored rounded to 4 decimals,
  so a clear motif can show score == bar (proteome 0.14: 2 of 13,641). Read "clear" from the flag, never by comparing
  the stored numbers (user 2026-12-04, option A).

Consensus
  Per column (held by >= max(2, 25 %) of the piece's rows): its top letter when >= 50 %; else the smallest set of 2,
  then 3, similar letters (pairwise BLOSUM62 >= 1), each >= 10 %, together >= 60 %, in brackets; else x
  (scrims.motif_align's rule of 2026-10-09). A letter is kept only when its column's bits >= CONS_LEVEL (0.75; 7.5 %
  of scrambled columns pass); else x. Leading / trailing x trimmed; pieces joined by " / ". Shown only for clear motifs.
"""

from __future__ import annotations

import collections
import itertools
import math
import random

AA = "ARNDCQEGHILKMFPSTWYV"
_BGR = [0.078, 0.051, 0.041, 0.052, 0.024, 0.034, 0.059, 0.083, 0.025, 0.062, 0.092, 0.056, 0.024, 0.044,
        0.043, 0.059, 0.055, 0.014, 0.034, 0.072]
BG = [x / sum(_BGR) for x in _BGR]
_BL = """A 4 -1 -2 -2 0 -1 -1 0 -2 -1 -1 -1 -1 -2 -1 1 0 -3 -2 0
R -1 5 0 -2 -3 1 0 -2 0 -3 -2 2 -1 -3 -2 -1 -1 -3 -2 -3
N -2 0 6 1 -3 0 0 0 1 -3 -3 0 -2 -3 -2 1 0 -4 -2 -3
D -2 -2 1 6 -3 0 2 -1 -1 -3 -4 -1 -3 -3 -1 0 -1 -4 -3 -3
C 0 -3 -3 -3 9 -3 -4 -3 -3 -1 -1 -3 -1 -2 -3 -1 -1 -2 -2 -1
Q -1 1 0 0 -3 5 2 -2 0 -3 -2 1 0 -3 -1 0 -1 -2 -1 -2
E -1 0 0 2 -4 2 5 -2 0 -3 -3 1 -2 -3 -1 0 -1 -3 -2 -2
G 0 -2 0 -1 -3 -2 -2 6 -2 -4 -4 -2 -3 -3 -2 0 -2 -2 -3 -3
H -2 0 1 -1 -3 0 0 -2 8 -3 -3 -1 -2 -1 -2 -1 -2 -2 2 -3
I -1 -3 -3 -3 -1 -3 -3 -4 -3 4 2 -3 1 0 -3 -2 -1 -3 -1 3
L -1 -2 -3 -4 -1 -2 -3 -4 -3 2 4 -2 2 0 -3 -2 -1 -2 -1 1
K -1 2 0 -1 -3 1 1 -2 -1 -3 -2 5 -1 -3 -1 0 -1 -3 -2 -2
M -1 -1 -2 -3 -1 0 -2 -3 -2 1 2 -1 5 0 -2 -1 -1 -1 -1 1
F -2 -3 -3 -3 -2 -3 -3 -3 -1 0 0 -3 0 6 -4 -2 -2 1 3 -1
P -1 -2 -2 -1 -3 -1 -1 -2 -2 -3 -3 -1 -2 -4 7 -1 -1 -4 -3 -2
S 1 -1 1 0 -1 0 0 0 -1 -2 -2 0 -1 -2 -1 4 1 -3 -2 -2
T 0 -1 0 -1 -1 -1 -1 -2 -2 -1 -1 -1 -1 -2 -1 1 5 -2 -2 0
W -3 -3 -4 -4 -2 -2 -3 -2 -2 -3 -2 -3 -1 1 -4 -3 -2 11 2 -3
Y -2 -2 -2 -3 -2 -1 -2 -3 2 -1 -1 -2 -1 3 -3 -2 -2 2 7 -1
V 0 -3 -3 -3 -1 -2 -2 -3 -3 3 1 -2 1 -1 -2 -2 0 -3 -1 4"""
BL = {}
for _ln in _BL.splitlines():
    _p = _ln.split()
    for _b, _v in zip(AA, _p[1:]):
        BL[_p[0], _b] = float(_v)
SIMILAR = {a + b if a < b else b + a for a in AA for b in AA if a != b and BL[a, b] >= 1}   # = motif_align.SIMILAR

W_ANCHOR, ANCHOR_MISS = 12.0, -6.0       # contact shared with the column / contacts on both sides but disjoint
GAP_OPEN, GAP_EXT = 10.0, 1.0
REFINE = 2
SITE_GAP = 10                            # mapped residues further apart = separate sites (the engine's MAX_SPAN)
N_SCRAMBLED = 100
Q_CLEAR = 0.05
CONS_LEVEL = 0.75                        # bits per column a consensus letter needs
NEG = -1e18
H_BG = -sum(p * math.log2(p) for p in BG)
_E = {}


# ------------------------------------------------------------------------------------------------ rows
def motif_pieces(elements, motif, touching, letter_of):
    """[{elements, rows: [{id, lo, hi, letters, feats}]}] for one motif.
    `elements` = the interface's elements, each {positions, carriers: [{id, map: {bait position: partner residue}}]};
    `touching` = {partner: {bait position: [partner residues]}}; `letter_of(partner, residue)` -> one-letter code or
    None. A row whose letters are not all known is left out."""
    per_el = []
    for i in motif["elements"]:
        el = elements[i]
        pos = {str(b) for b in el["positions"]}
        rows = {}
        for car in el["carriers"]:
            mp = {str(b): int(r) for b, r in car["map"].items()}
            contact = collections.defaultdict(set)
            for b, r in mp.items():
                contact[r].add(b)
            for b, rs in ((touching or {}).get(car["id"]) or {}).items():
                if str(b) in pos:
                    for r in rs:
                        contact[int(r)].add(str(b))
            rows[car["id"]] = {"lo": min(mp.values()), "hi": max(mp.values()), "mapped": set(mp.values()),
                               "contact": contact}
        per_el.append((i, rows))
    par = list(range(len(per_el)))

    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x
    for a in range(len(per_el)):
        for b in range(a + 1, len(per_el)):
            A, B = per_el[a][1], per_el[b][1]
            if any(c in B and A[c]["lo"] <= B[c]["hi"] and B[c]["lo"] <= A[c]["hi"] for c in A):
                par[find(a)] = find(b)
    groups = collections.defaultdict(list)
    for k in range(len(per_el)):
        groups[find(k)].append(k)
    out = []
    for ks in sorted(groups.values(), key=min):
        merged = {}
        for k in ks:
            for c, r in per_el[k][1].items():
                m = merged.setdefault(c, {"mapped": set(), "contact": collections.defaultdict(set)})
                m["mapped"] |= r["mapped"]
                for res, bs in r["contact"].items():
                    m["contact"][res] |= bs
        kept = []
        for c in sorted(merged):
            r = merged[c]
            sites = []
            for x in sorted(r["mapped"]):
                if sites and x - sites[-1][-1] <= SITE_GAP:
                    sites[-1].append(x)
                else:
                    sites.append([x])
            main = max(sites, key=len)                       # ties: the first (N-terminal) site
            lo, hi = main[0], main[-1]
            letters = [letter_of(c, x) for x in range(lo, hi + 1)]
            if any(x is None for x in letters):
                continue
            kept.append({"id": c, "lo": lo, "hi": hi, "letters": letters,
                         "feats": [frozenset(r["contact"].get(x, ())) for x in range(lo, hi + 1)]})
        if kept:
            out.append({"elements": [per_el[k][0] for k in ks], "rows": kept})
    return out


# ------------------------------------------------------------------------------------------------ aligner
def _match(letter, feats, col):
    s = col["sc"].get(letter, -4.0)
    if feats and col["bait"]:
        share = sum(k for b, k in col["bait"].items() if b in feats)
        s += W_ANCHOR * min(1.0, share / col["n"]) if share else ANCHOR_MISS
    return s


def _align_row(letters, feats, cols):
    """Gotoh, semi-global (free end gaps on both sides): (score, path [(residue index | None, column | None)])."""
    L, C = len(letters), len(cols)
    M = [[NEG] * (C + 1) for _ in range(L + 1)]
    X = [[NEG] * (C + 1) for _ in range(L + 1)]          # residue inserted (gap in the profile)
    Y = [[NEG] * (C + 1) for _ in range(L + 1)]          # column skipped (gap in the row)
    M[0][0] = 0.0
    for i in range(1, L + 1):
        X[i][0] = 0.0
    for j in range(1, C + 1):
        Y[0][j] = 0.0
    for i in range(1, L + 1):
        li, fi = letters[i - 1], feats[i - 1]
        Mi, Xi, Yi, Mp, Xp, Yp = M[i], X[i], Y[i], M[i - 1], X[i - 1], Y[i - 1]
        for j in range(1, C + 1):
            Mi[j] = max(Mp[j - 1], Xp[j - 1], Yp[j - 1]) + _match(li, fi, cols[j - 1])
            Xi[j] = max(Mp[j] - GAP_OPEN, Xp[j] - GAP_EXT, Yp[j] - GAP_OPEN)
            Yi[j] = max(Mi[j - 1] - GAP_OPEN, Yi[j - 1] - GAP_EXT, Xi[j - 1] - GAP_OPEN)
    best, bi, bj, bs = NEG, L, C, "M"
    for i in range(L + 1):
        for nm, T in (("M", M), ("X", X), ("Y", Y)):
            if T[i][C] > best:
                best, bi, bj, bs = T[i][C], i, C, nm
    for j in range(C + 1):
        for nm, T in (("M", M), ("X", X), ("Y", Y)):
            if T[L][j] > best:
                best, bi, bj, bs = T[L][j], L, j, nm
    path = [(i, None) for i in range(L, bi, -1)] + [(None, j) for j in range(C, bj, -1)]
    i, j, st = bi, bj, bs
    while i > 0 or j > 0:
        if i == 0:
            path.append((None, j)); j -= 1; continue
        if j == 0:
            path.append((i, None)); i -= 1; continue
        if st == "M":
            path.append((i, j))
            st = max((M[i - 1][j - 1], "M"), (X[i - 1][j - 1], "X"), (Y[i - 1][j - 1], "Y"))[1]
            i -= 1; j -= 1
        elif st == "X":
            path.append((i, None))
            st = max((M[i - 1][j] - GAP_OPEN, "M"), (X[i - 1][j] - GAP_EXT, "X"), (Y[i - 1][j] - GAP_OPEN, "Y"))[1]
            i -= 1
        else:
            path.append((None, j))
            st = max((M[i][j - 1] - GAP_OPEN, "M"), (Y[i][j - 1] - GAP_EXT, "Y"), (X[i][j - 1] - GAP_OPEN, "X"))[1]
            j -= 1
    path.reverse()
    return best, [(None if a is None else a - 1, None if b is None else b - 1) for a, b in path]


def align_piece(rows, letters=None):
    """(columns [{row: residue index}], oriented letters per row, reversed flags, oriented contacts per row).
    `letters` replaces the rows' letters (scrambled versions)."""
    L = [list(x) for x in (letters or [r["letters"] for r in rows])]
    F = [list(r["feats"]) for r in rows]
    rev = [False] * len(rows)
    order = sorted(range(len(rows)), key=lambda k: (-sum(1 for f in rows[k]["feats"] if f), k))
    k0 = order[0]
    cols = [{k0: i} for i in range(len(L[k0]))]

    def summary(c):
        aa, bait = collections.Counter(), collections.Counter()
        for k, i in c.items():
            aa[L[k][i]] += 1
            for b in F[k][i]:
                bait[b] += 1
        n = len(c)
        return {"bait": bait, "n": n, "sc": {x: sum(BL.get((x, a), -4.0) * v for a, v in aa.items()) / n for x in AA}}

    def add(k, cols, try_both):
        S = [summary(c) for c in cols]
        sc, path = _align_row(L[k], F[k], S)
        if try_both:
            sb, pb = _align_row(L[k][::-1], F[k][::-1], S)
            if sb > sc:
                L[k], F[k], rev[k] = L[k][::-1], F[k][::-1], not rev[k]
                path = pb
        new = []
        for i, j in path:
            if j is None:
                new.append({k: i})
            else:
                c = dict(cols[j])
                if i is not None:
                    c[k] = i
                new.append(c)
        return new
    for k in order[1:]:
        cols = add(k, cols, True)
    for _ in range(REFINE):
        for k in order:
            rest = [c for c in ({q: i for q, i in c.items() if q != k} for c in cols) if c]
            if rest:
                cols = add(k, rest, k != k0)
    return cols, L, rev, F


# ------------------------------------------------------------------------------------------------ scores
def _entropy(cnt):
    n = sum(cnt.values())
    return -sum(v / n * math.log2(v / n) for v in cnt.values() if v)


def small_sample_deficit(n):
    """e(n): how much lower the letter entropy of n background letters is than H_bg, on average (Monte Carlo,
    4000 draws, seeded by n -- the same value on every run)."""
    if n not in _E:
        rng = random.Random(n)
        _E[n] = H_BG - sum(_entropy(collections.Counter(rng.choices(AA, BG, k=n))) for _ in range(4000)) / 4000
    return _E[n]


def column_bits(cnt, n_rows):
    n = sum(cnt.values())
    return max(0.0, H_BG - _entropy(cnt) - small_sample_deficit(n)) * n / n_rows if n >= 2 else 0.0


def _bracket(top):
    pool = [(l, v) for l, v in top[:6] if v >= 0.1]
    for k in (2, 3):
        best = None
        for combo in itertools.combinations(range(len(pool)), k):
            ls = [pool[i][0] for i in combo]
            if not all((a + b if a < b else b + a) in SIMILAR for a, b in itertools.combinations(ls, 2)):
                continue
            s = sum(pool[i][1] for i in combo)
            if s >= 0.6 - 1e-12 and (best is None or s > best[1] + 1e-12):
                best = (ls, s)
        if best:
            return "[" + "".join(sorted(best[0])) + "]"
    return None


def _score(pieces, letters=None, detail=False):
    """(score, filled columns[, per piece (cols, letters, reversed, contacts, consensus, column tokens)])."""
    T = filled = 0.0
    out = []
    for pi, p in enumerate(pieces):
        cols, L, rev, F = align_piece(p["rows"], letters[pi] if letters else None)
        R = len(p["rows"])
        need = max(2, math.ceil(0.25 * R))
        toks = []
        for c in cols:
            cnt = collections.Counter(L[k][i] for k, i in c.items())
            n = len(c)
            b = column_bits(cnt, R)
            if n >= 2:
                T += b
                filled += n / R
            if detail:
                top = sorted(((l, v / n) for l, v in cnt.items()), key=lambda t: (-t[1], t[0]))
                tok = "-" if n < need else (top[0][0] if top[0][1] >= 0.5 else (_bracket(top) or "x"))
                toks.append("x" if tok not in ("-", "x") and b < CONS_LEVEL else tok)
        if detail:
            core = [j for j, t in enumerate(toks) if t not in ("-", "x")]
            cons = "".join(t if t != "-" else "x" for t in toks[core[0]:core[-1] + 1]) if core else None
            out.append((cols, L, rev, F, cons, toks))
    s = T / filled / H_BG if filled else 0.0
    return (s, filled, out) if detail else (s, filled)


def motif_profile(pieces, seed, n_scrambled=N_SCRAMBLED):
    """The motif's profile: {score, p, n_scrambled, scrambled_mean, scrambled_top, consensus, pieces:
    [{elements, contact_columns, consensus_columns, rows: [{id, lo, hi, reversed, aligned}]}]} or None without a piece
    of >= 2 rows.
    `clear` and `bar` are set by mark_clear."""
    pieces = [p for p in pieces if len(p["rows"]) >= 2]
    if not pieces:
        return None
    s, filled, det = _score(pieces, detail=True)
    rng = random.Random(seed)
    null = []
    for _ in range(n_scrambled):
        lp = []
        for p in pieces:
            L = []
            for r in p["rows"]:
                x = list(r["letters"])
                rng.shuffle(x)
                L.append(x)
            lp.append(L)
        null.append(_score(pieces, lp)[0])
    out_pieces = []
    for p, (cols, L, rev, F, _, toks) in zip(pieces, det):
        out_pieces.append({
            "elements": [int(e) for e in p["elements"]],
            "contact_columns": "".join("*" if any(F[k][i] for k, i in c.items()) else "." for c in cols),
            # 2026-12-04: "*" = a column with a consensus letter (a DEFINING position; scrims.motif_conservation)
            "consensus_columns": "".join("." if t in ("-", "x") else "*" for t in toks),
            "rows": [{"id": r["id"], "lo": r["lo"], "hi": r["hi"], "reversed": rev[k],
                      "aligned": "".join(L[k][c[k]] if k in c else "-" for c in cols)}
                     for k, r in enumerate(p["rows"])]})
    cons = [d[4] for d in det if d[4]]
    return {"score": round(s, 4), "filled_columns": round(filled, 2),
            "p": (1 + sum(x >= s - 1e-12 for x in null)) / (1 + len(null)), "n_scrambled": len(null),
            "scrambled_mean": round(sum(null) / len(null), 4) if null else None,
            "scrambled_top": [round(x, 4) for x in sorted(null, reverse=True)[:n_top(len(null))]],
            "consensus": " / ".join(cons) if cons else None, "pieces": out_pieces}


def n_top(n_scrambled, q=Q_CLEAR):
    """How many of the highest scrambled scores to keep: the bar's rank is at most floor(q (1 + N))."""
    return max(1, math.floor(q * (1 + n_scrambled) + 1e-9))


def mark_clear(profiles, q=Q_CLEAR):
    """Benjamini-Hochberg across the given profiles (every motif of the run): sets `clear` and `bar` on each; returns
    the p threshold (0.0 when none passes)."""
    ps = sorted(pr["p"] for pr in profiles if pr is not None)
    m = len(ps)
    k = max([i + 1 for i, p in enumerate(ps) if p <= q * (i + 1) / m] or [0])
    thr = ps[k - 1] if k else 0.0
    for pr in profiles:
        if pr is not None:
            pr["clear"] = bool(k) and pr["p"] <= thr
            K = math.floor(thr * (1 + pr.get("n_scrambled", N_SCRAMBLED)) - 1 + 1e-9) if k else -1
            top = pr.get("scrambled_top") or []
            pr["bar"] = top[K] if 0 <= K < len(top) else None
    return thr
