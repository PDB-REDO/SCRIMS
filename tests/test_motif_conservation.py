"""Motif conservation (scrims.motif_conservation, redesigned 2026-12-04): per-residue entropy with the coverage rule,
defining positions from the profile, co-conservation of motif and pocket per vertebrate genome, extraction from the
ortholog archive. Synthetic data."""
import hashlib
import io
import json
import tarfile

import numpy as np

from scrims.motif_conservation import (EntropyTable, GenomeStore, _kept, co_conservation, defining_positions,
                                       extract, motif_conservation, residue_value)
from scrims.motif_profile import SIMILAR

BAIT = "MKVLAAWEDS" * 3                                       # 30 residues; pocket = 3, 7, 8
PART = "GGGPLDLSGGGG"                                         # motif PLDLS at 4-8
VERT = "Danio:Cyprinidae:Cypriniformes:Actinopteri:Chordata"
TUNI = "Ciona:Cionidae:Phlebobranchia:Ascidiacea:Chordata"   # a tunicate: not a vertebrate


def _track(tmp, seqs):
    d = tmp / "tracks"; d.mkdir()
    (d / "meta.json").write_text(json.dumps({"source": "test archive; x"}))
    lines = ["uniprot\tlength\tsha1\tn_rows\tn_rows_dropped"]
    for u, (seq, ent, cov) in seqs.items():
        np.savez_compressed(d / f"{u}.npz", query=np.array(seq), entropy=np.array(ent, "f4"),
                            coverage=np.array(cov, "f4"), n_rows=np.int32(10))
        lines.append(f"{u}\t{len(seq)}\t{hashlib.sha1(seq.encode()).hexdigest()}\t10\t0")
    (d / "index.tsv").write_text("\n".join(lines) + "\n")
    return EntropyTable(d)


def _store(tmp, prots):
    d = tmp / "genomes"; d.mkdir()
    for u, (pos, rows) in prots.items():
        np.savez_compressed(d / f"{u}.npz", positions=np.array(pos, np.int32), acc=np.array(list(rows)),
                            res=np.array(list(rows.values())))
    return GenomeStore(d)


def test_residue_value_needs_half_the_genomes():
    t = {"entropy": np.array([1.0, 0.8, np.nan]), "coverage": np.array([0.9, 0.4, 0.0])}
    assert residue_value(t, 1) == 1.0 and residue_value(t, 2) is None and residue_value(t, 3) is None
    assert residue_value(t, 4) is None and residue_value(None, 1) is None


def test_defining_positions_follow_the_consensus_columns_and_reversed_rows():
    pf = {"pieces": [{"consensus_columns": ".**.*",
                      "rows": [{"id": "a", "lo": 4, "hi": 8, "reversed": False, "aligned": "PLDLS"},
                               {"id": "b", "lo": 20, "hi": 23, "reversed": True, "aligned": "-LDLS"}]}]}
    assert defining_positions(pf) == {"a": [5, 6, 8], "b": [20, 22, 23]}        # b read C->N: L23 D22 L21 S20


def test_co_conservation_counts_genomes_where_motif_and_pocket_are_both_kept(tmp_path):
    ent = _track(tmp_path, {"B1": (BAIT, [1.0] * 30, [1.0] * 30), "P1": (PART, [1.0] * 12, [1.0] * 12)})
    pocket, pos = [3, 7, 8], [4, 5, 6, 7, 8]                  # human: VWE / PLDLS
    store = _store(tmp_path, {
        "B1": (pocket, {"g1": "VWE", "g2": "IWD", "g3": "VWE", "g4": "VWE", "g5": "---", "g6": "VWE"}),
        "P1": (pos, {"g1": "PLDLS", "g2": "PIDLT", "g3": "PLKLS", "g4": "-----", "g5": "PLDLS", "g6": "PL-LS"})})
    v, n, few = co_conservation(BAIT, pocket, PART, pos, ent, store, SIMILAR)
    # g1 both identical; g2 similar on both sides (I~V, D~E, I~L, T~S); g3 K for D -> lost; g4 / g5 region absent
    # -> left out; g6 partial gap -> lost. 4 genomes counted, 2 kept.
    assert (v, n, few) == (0.5, 4, False)
    (tmp_path / "x").mkdir()
    store2 = _store(tmp_path / "x", {
        "B1": (pocket, {f"g{i}": "VWE" for i in range(6)}),
        "P1": (pos, {"g0": "PLDLS", "g1": "PLDLS"})})         # partner orthologs in 2 of 6 genomes
    assert co_conservation(BAIT, pocket, PART, pos, ent, store2, SIMILAR) == (None, 2, True)
    assert co_conservation(BAIT, pocket, PART, [], ent, store, SIMILAR) == (None, 0, None)


def test_positions_without_a_residue_value_are_left_out_of_the_kept_test(tmp_path):
    # bait residue 8 is covered by < 50 % of the genomes (no per-residue value): its gap must not make the pocket lost
    cov = [1.0] * 30; cov[7] = 0.3
    ent = _track(tmp_path, {"B1": (BAIT, [1.0] * 30, cov), "P1": (PART, [1.0] * 12, [1.0] * 12)})
    pocket, pos = [3, 7, 8], [4, 5, 6, 7, 8]
    store = _store(tmp_path, {"B1": (pocket, {"g1": "VW-", "g2": "VW-", "g3": "VKE"}),
                              "P1": (pos, {"g1": "PLDLS", "g2": "PLDLS", "g3": "PLDLS"})})
    assert co_conservation(BAIT, pocket, PART, pos, ent, store, SIMILAR) == (round(2 / 3, 4), 3, False)
    assert co_conservation(BAIT, [8], PART, pos, ent, store, SIMILAR) == (None, 0, True)   # nothing covered


def test_a_side_is_kept_when_90_percent_of_its_positions_are_kept(tmp_path):
    # 10-residue pocket (bait 1-10 = MKVLAAWEDS): one change (M -> W) or one gap still kept, two changes lost;
    # a 5-residue motif side needs all 5 (90 % of 5 rounds up to 5)
    ent = _track(tmp_path, {"B1": (BAIT, [1.0] * 30, [1.0] * 30), "P1": (PART, [1.0] * 12, [1.0] * 12)})
    pocket, pos = list(range(1, 11)), [4, 5, 6, 7, 8]
    store = _store(tmp_path, {"B1": (pocket, {"g1": "WKVLAAWEDS", "g2": "WWVLAAWEDS", "g3": "MKVLAAWED-"}),
                              "P1": (pos, {"g1": "PLDLS", "g2": "PLDLS", "g3": "PLDLS"})})
    assert co_conservation(BAIT, pocket, PART, pos, ent, store, SIMILAR) == (round(2 / 3, 4), 3, False)
    assert _kept("PLDLS", "PLKLS", SIMILAR) is False and _kept("PLDLS", "PIDLT", SIMILAR) is True


def test_unclear_motif_gets_per_residue_values_only(tmp_path):
    ent = _track(tmp_path, {"B1": (BAIT, [0.9] * 30, [1.0] * 30),
                            "P1": (PART, [0.5, 0.5, 0.5, 1.0, 0.9, 1.0, 1.0, 1.0, 0.5, 0.5, 0.5, 0.5], [0.3] + [1.0] * 11)})
    prof = {"clear": False, "pieces": [{"consensus_columns": "*****",
                                        "rows": [{"id": "p", "lo": 1, "hi": 5, "reversed": False, "aligned": "GGGPL"}]}]}
    c = motif_conservation({"carriers": ["p", "q"], "positions": [3, 7], "profile": prof}, {"p": PART}, BAIT, ent,
                           store=None)
    assert c["co_conservation"] is None and c["n_partners"] == 0 and c["depth"] == "vertebrates"
    assert c["partners"]["p"]["rows"][0]["entropy"] == [None, 0.5, 0.5, 1.0, 0.9]      # residue 1: coverage 0.3
    assert c["pocket"] == {"positions": [3, 7], "entropy": [0.9, 0.9]}
    assert c["partners"]["q"]["rows"] == []


def test_extract_keeps_vertebrate_genomes_at_the_needed_positions(tmp_path):
    a3m = "\n".join([">mask", "*" * 12, ">query", PART, f">GCA_1.1 {VERT}", "GGGPLDLSGGGG",
                     f">GCA_2.1 {VERT}", "GGGPLaDLSGGGG",                 # lowercase insertion is dropped
                     f">GCA_3.1 {TUNI}", "GGGAAAAAGGGG"]) + "\n"
    buf = io.BytesIO(a3m.encode())
    arch = tmp_path / "a.tar.gz"
    with tarfile.open(arch, "w:gz") as t:
        info = tarfile.TarInfo("protein_omicMSAs/alns/P1.a3m"); info.size = len(buf.getvalue())
        t.addfile(info, buf)
    assert extract(arch, {"P1": {4, 6}, "ZZ": {1}}, tmp_path / "g", workers=1) == {}
    s = GenomeStore(tmp_path / "g")
    assert s.at("P1", [4, 6]) == {"GCA_1.1": "PD", "GCA_2.1": "PD"} and s.at("ZZ", [1]) is None
    assert extract(arch, {"P1": {4, 8}}, tmp_path / "g", workers=1) == {}       # a stored file without 8 is redone
    assert GenomeStore(tmp_path / "g").at("P1", [4, 8]) == {"GCA_1.1": "PS", "GCA_2.1": "PS"}
