"""Per-motif evolutionary conservation (scrims.motif_conservation, 2026-12-02): same-state score and percentile of a
partner stretch against its own protein, and the motif summary (medians over partners). Synthetic tracks."""
import hashlib

import numpy as np

from scrims.motif_conservation import motif_conservation, stretch_scores


def _protein(L=200, stretch=(101, 110), conserved=0.9, dis_bg=0.3, ord_bg=0.7):
    """Residues 1-100 ordered (JSD ord_bg), 101-200 disordered (JSD dis_bg) with a conserved motif stretch."""
    j = np.r_[np.full(100, ord_bg), np.full(L - 100, dis_bg)].astype(float)
    j[stretch[0] - 1:stretch[1]] = conserved
    dis = np.r_[np.zeros(100, bool), np.ones(L - 100, bool)]
    return j, dis


def test_disordered_stretch_is_compared_with_disordered_background():
    j, dis = _protein()
    free = np.ones(200, bool); free[100:110] = False
    s = stretch_scores(j, dis, 101, 110, free)
    assert abs(s["stretch_jsd"] - 0.9) < 1e-9
    assert abs(s["score"] - (0.9 - 0.3)) < 1e-9            # vs the disordered mean, not the whole protein (0.48)
    assert s["percentile"] == 100.0                          # beats every disordered window


def test_known_motif_stretches_are_left_out_of_the_reference():
    j, dis = _protein()
    j[150:160] = 0.95                                        # a second conserved motif in the same region
    free = np.ones(200, bool); free[100:110] = False
    with_other = stretch_scores(j, dis, 101, 110, free)["score"]
    free[150:160] = False                                    # leave it out, as a known motif stretch
    without = stretch_scores(j, dis, 101, 110, free)["score"]
    assert without > with_other and abs(without - 0.6) < 1e-9


def test_mostly_unscored_stretch_gives_no_value():
    j, dis = _protein()
    j[100:106] = np.nan                                      # 6 of 10 residues unscored
    free = np.ones(200, bool); free[100:110] = False
    assert stretch_scores(j, dis, 101, 110, free) is None


class _Table:
    def __init__(self, seq, j, dis):
        self.seq, self.j, self.dis = seq, j, dis
        self.source = "test"

    def lookup(self, seq):                                   # conservation table and monomer table in one
        if seq != self.seq:
            return None
        return {"masked": np.zeros(len(seq), bool), "mammals": self.j, "vertebrates": self.j,
                "rsa25": np.where(self.dis, 0.9, 0.1)}


def test_motif_summary_is_the_median_over_partners_with_data():
    seq = "A" * 200
    j, dis = _protein()
    t = _Table(seq, j, dis)
    motif = {"carriers": ["p1", "p2", "p3"],
             "touching": {"p1": {"5": [101, 110]}, "p2": {"5": [101, 110]}, "p3": {"5": [101, 110]}}}
    seqs = {"p1": seq, "p2": seq, "p3": "C" * 200}           # p3 has no table entry
    known = {hashlib.sha1(seq.encode()).hexdigest(): set(range(100, 110))}
    c = motif_conservation(motif, seqs, t, t, known)
    assert c["mammals"]["n_partners"] == 2 and abs(c["mammals"]["score"] - 0.6) < 1e-9
    assert c["partners"]["p3"]["mammals"] is None and set(c["partners"]) == {"p1", "p2", "p3"}
