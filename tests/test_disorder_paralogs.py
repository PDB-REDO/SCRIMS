"""Per-motif annotation added 2026-12-02: linear / mixed / domain-like (scrims.disorder) and related partners
(scrims.paralogs). Neither is used by the statistics."""
import hashlib

import numpy as np

from scrims.disorder import CUT, classify_motif, partner_sequence, smooth
from scrims.paralogs import Identities, families, paralog_summary


class _Table:
    """A monomer table in memory: sequence -> rsa25."""

    def __init__(self, by_seq):
        self.by = {hashlib.sha1(s.encode()).hexdigest(): v for s, v in by_seq.items()}

    def source(self):
        return "test"

    def lookup(self, seq):
        v = self.by.get(hashlib.sha1(seq.encode()).hexdigest())
        return None if v is None else {"entry": "x", "rsa25": np.array(v), "plddt": None}


def _motif(n_dis, n_ord, n_missing=0):
    seqs, table, touching = {}, {}, {}
    for k in range(n_dis + n_ord + n_missing):
        s = "ACDEFGHIKL"[k % 10] * 30 + str(k)            # unique sequence per partner
        s = s[:-1] + "ACDEFGHIKL"[(k + 3) % 10]
        seqs[f"p{k}"] = s + "M" * k
        if k < n_dis + n_ord:
            table[seqs[f"p{k}"]] = [0.9 if k < n_dis else 0.2] * len(seqs[f"p{k}"])
        touching[f"p{k}"] = {"10": [5, 6], "12": [9]}
    return list(seqs), touching, seqs, _Table(table)


def test_labels_follow_the_share_of_disordered_partners():
    for n_dis, n_ord, want in ((3, 0, "linear"), (2, 2, "linear"), (1, 3, "mixed"), (0, 4, "domain-like")):
        cars, touching, seqs, table = _motif(n_dis, n_ord)
        k = classify_motif(cars, touching, seqs, table)
        assert k["label"] == want, (n_dis, n_ord, k["label"])
        assert k["n_partners_disordered"] == n_dis and k["n_partners_with_data"] == n_dis + n_ord


def test_missing_monomers_are_counted_out_not_guessed():
    cars, touching, seqs, table = _motif(1, 1, n_missing=3)
    k = classify_motif(cars, touching, seqs, table)
    assert k["label"] == "too few partners with data" and k["n_partners_with_data"] == 2
    assert "disordered" not in k["partners"]["p4"] and k["partners"]["p4"]["span"] == 5
    cars, touching, seqs, _ = _motif(0, 0, n_missing=3)
    assert classify_motif(cars, touching, seqs, _Table({}))["label"] == "no data"
    assert classify_motif(cars, touching, seqs, None)["label"] == "not computed"


def test_stretch_span_and_pieces():
    cars, touching, seqs, table = _motif(3, 0)
    touching["p0"] = {"10": [5], "12": [6], "14": [20]}          # gap of 14 > 3 -> two pieces
    p0 = classify_motif(cars, touching, seqs, table)["partners"]["p0"]
    assert p0["span"] == 16 and p0["pieces"] == 2 and p0["score"] > CUT


def test_smooth_is_the_alphafold_disorder_window():
    x = np.arange(40, dtype=float)
    want = np.convolve(np.pad(x, (12, 12), "reflect"), np.ones(25) / 25, "valid")
    assert np.allclose(smooth(list(x)), want) and len(smooth(list(x))) == 40


def test_partner_sequence_needs_residues_numbered_one_to_length():
    assert partner_sequence({1: "A", 2: "C", 3: "D"}) == "ACD"
    assert partner_sequence({2: "C", 3: "D"}) is None


def test_families_use_complete_linkage_no_chaining():
    """a-b and b-c are related, a-c is not: single linkage would chain all three into one; complete linkage keeps
    a family where EVERY pair is related."""
    ident = {("a", "b"): 0.6, ("b", "c"): 0.6, ("a", "c"): 0.1}
    f = lambda x, y: 1.0 if x == y else ident[(min(x, y), max(x, y))]
    cl = families(["a", "b", "c"], f)
    assert sorted(map(len, cl)) == [1, 2]
    s = paralog_summary(["a", "b", "c"], f)
    assert s["n_families"] == 2 and s["n_partners_with_paralog"] == 2 and s["largest_family"] == 2
    assert s["family_of"]["a"] == s["family_of"]["b"] == "F1" and s["family_of"]["c"] == "F2"


def test_identity_is_over_the_shorter_chain():
    long_ = "MKTAYIAKQRQISFVKSHFSRQ" * 3
    ident = Identities({"x": long_, "y": long_[:22], "z": "W" * 66})
    assert ident("x", "y") == 1.0 and ident("x", "z") == 0.0
