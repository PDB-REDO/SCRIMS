"""The partner-side profile (scrims.motif_profile, 2026-12-04): rows, anchored alignment, score, verdict, consensus."""
import random

from scrims.motif_profile import CONS_LEVEL, mark_clear, motif_pieces, motif_profile


def _motif(stretches, positions=(101, 104, 107)):
    """stretches: {partner: (start residue, letters, reversed)}; each partner's mapped residues = the first, middle and
    last letter of its stretch on the bait positions (reversed partners map them the other way round)."""
    seqs, carriers, touching = {}, [], {}
    for c, (start, letters, rev) in stretches.items():
        seqs[c] = {start + i: a for i, a in enumerate(letters)}
        res = [start, start + len(letters) // 2, start + len(letters) - 1]
        if rev:
            res = res[::-1]
        carriers.append({"id": c, "map": {str(b): r for b, r in zip(positions, res)}})
        touching[c] = {str(b): [r] for b, r in zip(positions, res)}
    elements = [{"positions": list(positions), "carriers": carriers}]
    motif = {"elements": [0], "carriers": [c["id"] for c in carriers]}
    return motif_pieces(elements, motif, touching, lambda c, x: seqs.get(c, {}).get(x))


def test_one_row_per_partner_main_site_only():
    seqs = {"a": {i: "A" for i in range(1, 500)}}
    elements = [{"positions": [10, 12, 14], "carriers": [{"id": "a", "map": {"10": 5, "12": 7, "14": 8}}]},
                {"positions": [30, 32], "carriers": [{"id": "a", "map": {"30": 400, "32": 402}}]}]
    # both elements share the partner but its stretches do not overlap -> two pieces, each with its own site
    p = motif_pieces(elements, {"elements": [0, 1]}, {}, lambda c, x: seqs[c].get(x))
    assert [(r["lo"], r["hi"]) for q in p for r in q["rows"]] == [(5, 8), (400, 402)]
    # one element mapping the partner at two far-apart sites -> the site with more mapped residues
    elements = [{"positions": [10, 12, 14, 16, 18],
                 "carriers": [{"id": "a", "map": {"10": 5, "12": 7, "14": 8, "16": 400, "18": 402}}]}]
    p = motif_pieces(elements, {"elements": [0]}, {}, lambda c, x: seqs[c].get(x))
    assert [(r["lo"], r["hi"]) for r in p[0]["rows"]] == [(5, 8)]


def test_a_shared_sequence_is_clear_and_random_letters_are_not():
    rng = random.Random(1)
    same = _motif({f"p{k}": (10 * k + 1, "EFFDAPE", False) for k in range(12)})
    pr = motif_profile(same, "t1", 50)
    assert pr["score"] > 0.5 and pr["p"] < 0.05 and pr["consensus"] == "EFFDAPE"
    ps = []                                           # random letters: about 5 % or fewer beat their scrambled versions
    for t in range(20):
        noise = _motif({f"p{k}": (20 * k + 1, "".join(rng.choice("ACDEFGHIKLMNPQRSTVWY") for _ in range(7)), False)
                        for k in range(8)})
        pr = motif_profile(noise, f"t2{t}", 30)
        assert pr["score"] < 0.2
        ps.append(pr["p"])
    assert sum(p <= 0.05 for p in ps) <= 2


def test_a_partner_binding_the_other_way_round_is_read_reversed():
    rows = {f"p{k}": (10 * k + 1, "WDLSKT", False) for k in range(6)}
    rows["r"] = (500, "TKSLDW", True)                 # same residues, opposite direction on the bait
    pr = motif_profile(_motif(rows), "t3", 20)
    got = {r["id"]: r for r in pr["pieces"][0]["rows"]}
    assert got["r"]["reversed"] and got["r"]["aligned"].replace("-", "") == "WDLSKT"
    assert all(not got[c]["reversed"] for c in got if c != "r")


def test_consensus_drops_weak_columns():
    rng = random.Random(2)
    rows = {f"p{k}": (10 * k + 1, "L" + rng.choice("ACDEFGHIKMNPQRSTVWY") + "DLS", False) for k in range(10)}
    pr = motif_profile(_motif(rows), "t4", 20)
    assert pr["consensus"] == "LxDLS" and CONS_LEVEL == 0.75


def test_clear_is_benjamini_hochberg_across_the_run():
    prs = [{"p": p} for p in (0.0099, 0.0099, 0.02, 0.5, 0.9)] + [None]
    thr = mark_clear(prs)
    assert [pr["clear"] for pr in prs[:5]] == [True, True, True, False, False] and thr == 0.02
    prs = [{"p": 0.3}, {"p": 0.9}]
    assert mark_clear(prs) == 0.0 and not any(pr["clear"] for pr in prs)


def test_bar_is_the_score_needed_to_be_clear():
    """2026-12-04: `bar` = the (K+1)-th highest scrambled score, K = scrambled versions allowed to reach the score at
    the run's BH threshold; "score > bar" must equal "clear" for every motif (stored values are rounded to 4 decimals,
    so a clear motif may tie its bar)."""
    rng = random.Random(3)
    prs = []
    for t in range(12):
        same = 12 - t                                  # from fully shared to mostly random letters
        rows = {f"p{k}": (10 * k + 1, "EFFDAPE" if k < same else "".join(rng.choice("ACDEFGHIKLMNPQRSTVWY")
                                                                          for _ in range(7)), False) for k in range(12)}
        prs.append(motif_profile(_motif(rows), f"bar{t}", 100))
    assert all(len(pr["scrambled_top"]) == 5 and pr["scrambled_top"] == sorted(pr["scrambled_top"], reverse=True)
               for pr in prs)
    thr = mark_clear(prs)
    assert thr > 0 and any(pr["clear"] for pr in prs) and not all(pr["clear"] for pr in prs)
    for pr in prs:
        assert pr["bar"] is not None and (pr["score"] >= pr["bar"] if pr["clear"] else pr["score"] <= pr["bar"])
    prs = [{"p": 0.3, "score": 0.1, "scrambled_top": [0.2]}]
    mark_clear(prs)
    assert prs[0]["bar"] is None                       # nothing clear in the run -> no bar


def test_consensus_columns_mark_the_defining_positions():
    rng = random.Random(2)
    rows = {f"p{k}": (10 * k + 1, "L" + rng.choice("ACDEFGHIKMNPQRSTVWY") + "DLS", False) for k in range(10)}
    pr = motif_profile(_motif(rows), "t4", 20)
    pc = pr["pieces"][0]
    assert len(pc["consensus_columns"]) == len(pc["rows"][0]["aligned"])
    marked = "".join(a for a, m in zip(pc["rows"][0]["aligned"], pc["consensus_columns"]) if m == "*")
    assert marked == "LDLS" and pr["consensus"] == "LxDLS"
