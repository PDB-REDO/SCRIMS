"""
Which of a motif's partners are related: ANNOTATION only, never used by the statistics.

Added 2026-12-02 with the end of partner grouping (viz_int user decision: "no grouping at all", but acknowledge the
relatedness for downstream analyses). Every partner counts once in the motif engine; this module says which of a
motif's partners belong to one family, so a reader can see how many partners are paralogs.

  identity  identical aligned residues / the SHORTER chain, global alignment (BLOSUM62, gap open -10, extend -0.5)
            -- the measure the engine's grouping used; pairs sharing < 5 % of their 3-mers (Jaccard) are not aligned
            and count as unrelated (as before)
  family    complete linkage at identity >= ID_FAMILY (0.40): every pair inside a family is >= 0.40, so one short
            protein can never chain unrelated partners together (the flaw of the old single-linkage grouping;
            viz_int audit p16: e.g. MACC1 in one group with PICALM)
Per motif: n_families, n_partners_with_paralog (partners whose family holds >= 2 of the motif's partners),
largest_family, family_of {prediction: "F1", "F2", ...} (F1 = largest family; ties by first prediction id).
Note (viz_int, 7,012 motifs): motifs where one family dominates are NOT less reliable -- among linear motifs they are
more enriched for known ELM instances (16x vs 9x) -- so this is information, not a warning.
"""

from __future__ import annotations

import itertools

from Bio.Align import PairwiseAligner, substitution_matrices

ID_FAMILY, KMER_MIN = 0.40, 0.05


class Identities:
    """Pairwise identity between partner chains, computed once per pair and cached (one screen)."""

    def __init__(self, seqs):
        """`seqs` = {prediction: one-letter sequence of the partner chain}."""
        self.seqs = seqs
        self.km = {p: {s[i:i + 3] for i in range(len(s) - 2)} for p, s in seqs.items()}
        self.al = PairwiseAligner(mode="global", substitution_matrix=substitution_matrices.load("BLOSUM62"),
                                  open_gap_score=-10, extend_gap_score=-0.5)
        self.cache = {}

    def __call__(self, a, b):
        if a == b or self.seqs[a] == self.seqs[b]:
            return 1.0
        key = (min(a, b), max(a, b))
        if key not in self.cache:
            ka, kb = self.km[a], self.km[b]
            if not ka or not kb or len(ka & kb) / len(ka | kb) < KMER_MIN:
                self.cache[key] = 0.0
            else:
                A, B = self.seqs[a], self.seqs[b]
                aln = self.al.align(A, B)[0]
                same = sum(1 for (s1, e1), (s2, e2) in zip(*aln.aligned) for x, y in zip(A[s1:e1], B[s2:e2]) if x == y)
                self.cache[key] = same / min(len(A), len(B))
        return self.cache[key]


def families(carriers, ident):
    """Complete-linkage clusters at identity >= ID_FAMILY. Deterministic: carriers sorted, the first (lowest-index)
    pair of clusters whose every cross pair is linked is merged, repeated until none is."""
    cl = [[c] for c in sorted(carriers)]
    while True:
        hit = next(((i, j) for i, j in itertools.combinations(range(len(cl)), 2)
                    if all(ident(x, y) >= ID_FAMILY for x in cl[i] for y in cl[j])), None)
        if hit is None:
            return cl
        i, j = hit
        cl[i] = sorted(cl[i] + cl[j]); del cl[j]


def paralog_summary(carriers, ident):
    """The motif's `paralogs` annotation (see the module docstring)."""
    cl = sorted(families(carriers, ident), key=lambda c: (-len(c), c[0]))
    return {"n_families": len(cl), "n_partners_with_paralog": sum(len(c) for c in cl if len(c) >= 2),
            "largest_family": len(cl[0]) if cl else 0,
            "family_of": {p: f"F{k + 1}" for k, c in enumerate(cl) for p in c}}
