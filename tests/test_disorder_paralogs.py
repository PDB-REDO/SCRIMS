"""Per-motif annotation added 2026-12-02: linear / mixed / domain-like (scrims.disorder) and related partners
(scrims.paralogs). Neither is used by the statistics."""
import hashlib

import numpy as np

from scrims.disorder import classify_motif, partner_sequence, smooth
from scrims.paralogs import Identities, families, paralog_summary


class _Table:
    """A monomer table in memory: sequence -> (rsa25, ss)."""

    def __init__(self, by_seq):
        self.by = {hashlib.sha1(s.encode()).hexdigest(): v for s, v in by_seq.items()}

    def source(self):
        return "test"

    def lookup(self, seq):
        v = self.by.get(hashlib.sha1(seq.encode()).hexdigest())
        return None if v is None else {"entry": "x", "rsa25": np.array(v[0]), "plddt": None, "ss": v[1]}


def _partner(k, exposure, helix=False, length=60):
    s = ("ACDEFGHIKL"[k % 10] * length)[:-1] + "ACDEFGHIKLM"[k % 11] + "W" * k   # unique sequence per partner
    return s, ([exposure] * len(s), ("H" if helix else "C") * len(s))


def _motif(specs):
    """specs: [(exposure | None for no monomer, helix, touching residues)] -> carriers, touching, seqs, table."""
    seqs, table, touching = {}, {}, {}
    for k, (exp, helix, res) in enumerate(specs):
        s, mono = _partner(k, exp if exp is not None else 0.5, helix)
        seqs[f"p{k}"] = s
        if exp is not None:
            table[s] = mono
        touching[f"p{k}"] = {"10": list(res)}
    return list(seqs), touching, seqs, _Table(table)


SHORT, LONG = (5, 6, 9), (5, 9, 40)          # span 5 (<= 20) / span 36 (> 20)


def test_partner_classes_follow_span_exposure_and_helix():
    cars, touching, seqs, table = _motif([(0.9, False, SHORT), (0.2, False, SHORT), (0.9, False, LONG),
                                          (0.9, True, LONG), (0.2, True, LONG)])
    k = classify_motif(cars, touching, seqs, table)
    got = [k["partners"][c]["class"] for c in cars]
    assert got == ["linear", "domain loop", "multipartite", "long helix", "folded spread"]
    assert k["partners"]["p0"]["span"] == 5 and k["partners"]["p2"]["span"] == 36
    assert k["partners"]["p3"]["helix"] == 1.0 and k["partners"]["p0"]["exposure"] == 0.9


def test_motif_label_is_a_majority_with_no_minimum():
    E, B = (0.9, False, SHORT), (0.2, False, SHORT)
    M = (0.9, False, LONG)
    for specs, want in (([E], "linear"), ([E, B], "linear"), ([E, B, B], "mixed"), ([M, M, E], "multipartite"),
                        ([M, B, B], "mixed"), ([B, B], "domain-like")):
        k = classify_motif(*_motif(specs))
        assert k["label"] == want, (specs, k["label"])
    k = classify_motif(*_motif([(0.2, False, LONG), (0.2, False, LONG), B]))
    assert k["label"] == "domain-like" and k["description"] == "folded spread"
    assert k["partner_classes"] == {"domain loop": 1, "folded spread": 2}


def test_missing_monomers_are_counted_out_not_guessed():
    cars, touching, seqs, table = _motif([(0.9, False, SHORT), (None, False, SHORT), (None, False, SHORT)])
    k = classify_motif(cars, touching, seqs, table)
    assert k["label"] == "linear" and k["n_partners_with_data"] == 1
    assert "class" not in k["partners"]["p1"] and k["partners"]["p1"]["span"] == 5
    cars, touching, seqs, _ = _motif([(None, False, SHORT)] * 3)
    assert classify_motif(cars, touching, seqs, _Table({}))["label"] == "no data"
    assert classify_motif(cars, touching, seqs, None)["label"] == "not computed"


def test_stretch_span_and_pieces():
    cars, touching, seqs, table = _motif([(0.9, False, (5, 6, 20))])          # gap of 14 > 3 -> two pieces
    p0 = classify_motif(cars, touching, seqs, table)["partners"]["p0"]
    assert p0["span"] == 16 and p0["pieces"] == 2 and p0["class"] == "linear"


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
