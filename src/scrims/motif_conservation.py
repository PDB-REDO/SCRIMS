"""
Evolutionary conservation of each motif's partner stretches (2026-12-02; every rule agreed with the user, viz_int
MEMORY.md "conservation score specification" and the entries after it). Annotation only: never used by the motif
engine's statistics, the tiers or any filter.

Input: a per-residue conservation table (results/proteome_motifs_20261125/scripts/p20_omic_conservation.py) built
from the omicMSAs of Zhang ... Baker, Cong, Science 2025 (ortholog alignments from 21,414 eukaryotic genomes; CC BY
4.0): per human protein and depth (mammals; vertebrates), the Jensen-Shannon divergence of each column (Capra & Singh
2007; Henikoff weights, BLOSUM62 background, no gap penalty, no window; scored when >= 50 % of rows and >= 3 orders
have a residue), plus the omicMSA "low-quality" flag. And the monomer table (scrims.disorder) for each residue's
structural state. Both are looked up by the partner's exact sequence.

Per partner stretch (first..last partner residue touching the motif), per depth:
  stretch_jsd  mean JSD over the stretch's scored residues (needs >= half of the stretch scored, else null)
  score        stretch_jsd - composition-matched same-state reference: dis_share x mean JSD of the protein's
               disordered residues + (1 - dis_share) x mean of its ordered residues (25-residue-averaged RSA > 0.581
               in the AlphaFold monomer = disordered); the pools leave out every KNOWN motif stretch of the protein;
               a pool with < 30 residues is replaced by all scored non-motif residues
  percentile   rank (0-100, ties half) of stretch_jsd among same-length windows of the stretch's majority state lying
               fully outside the known motif stretches (all non-motif windows when < 20 such windows; null below 20)
  masked_share share of the stretch flagged low-quality in the omicMSA (information)
Per motif: medians over the partners with a value; n_partners = how many had one.

"Known motif stretches" = every motif stretch of that partner protein in the set being annotated: all documents of
the proteome in the post-pass (`python -m viz_int.motif_conservation`, two passes), or the motifs of the one screen
when called from scrims.screen.

    Same code as viz_int.motif_conservation (keep them identical). In SCRIMS it runs inside `scrims run --conservation
    TABLE --monomers TABLE`; the document post-pass at the end (main) is for the viz_int website documents.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from pathlib import Path

import numpy as np

CUT, MIN_REF, MIN_WINDOWS = 0.581, 30, 20
DEPTHS = ("mammals", "vertebrates")


class ConservationTable:
    """Read side of the p20 conservation table: per-residue JSD tracks of a protein found by its exact sequence."""

    def __init__(self, table_dir):
        self.dir = Path(table_dir)
        meta = json.loads((self.dir / "meta.json").read_text())
        self.source = f"omicMSA JSD ({meta.get('source', '').split(';')[0].strip()}; table {self.dir.name})"
        self.by_sha = {}
        for ln in (self.dir / "index.tsv").read_text().splitlines()[1:]:
            f = ln.split("\t")
            self.by_sha.setdefault(f[2], f[0])
        self._cache = {}

    def lookup(self, seq):
        u = self.by_sha.get(hashlib.sha1(seq.encode()).hexdigest())
        if u is None:
            return None
        if u not in self._cache:
            z = np.load(self.dir / f"{u}.npz")
            self._cache[u] = {"masked": z["masked"], **{d: z[f"{d}_jsd"] for d in DEPTHS}}
        return self._cache[u]


def stretch_scores(j, dis, lo, hi, free):
    """One partner stretch against one per-residue JSD track: {stretch_jsd, score, percentile} or None.
    Same computation as p21_conservation_calibrate.stretch_scores (keep them identical)."""
    n = hi - lo + 1
    st = j[lo - 1:hi]
    ok_st = ~np.isnan(st)
    if ok_st.mean() < 0.5:
        return None
    dis_share = float(dis[lo - 1:hi].mean())
    scored = free & ~np.isnan(j)
    pools = {}
    for name, sm in (("dis", dis), ("ord", ~dis)):
        p = scored & sm
        if p.sum() >= MIN_REF:
            pools[name] = float(j[p].mean())
        elif scored.any():
            pools[name] = float(j[scored].mean())
    if len(pools) < 2:
        return None
    s_ = float(st[ok_st].mean())
    want = dis if dis_share >= 0.5 else ~dis
    c = np.convolve((scored & want).astype(int), np.ones(n, int), "valid") == n
    wm = np.convolve(np.where(np.isnan(j), 0.0, j), np.ones(n) / n, "valid")
    means = wm[c]
    if len(means) < MIN_WINDOWS:
        means = wm[np.convolve(scored.astype(int), np.ones(n, int), "valid") == n]
    pct = (100 * (np.sum(means < s_) + 0.5 * np.sum(means == s_)) / len(means)) if len(means) >= MIN_WINDOWS else None
    return {"score": round(s_ - (dis_share * pools["dis"] + (1 - dis_share) * pools["ord"]), 4),
            "percentile": None if pct is None else round(float(pct), 1), "stretch_jsd": round(s_, 4)}


def _stretch(touch_c):
    res = sorted({int(r) for rs in (touch_c or {}).values() for r in rs})
    return (res[0], res[-1]) if res else None


def partner_sequences(doc):
    """{prediction: full partner sequence} from heatmap_confidence.binders (only when numbered from residue 1)."""
    out = {}
    for b in (doc.get("heatmap_confidence") or {}).get("binders") or []:
        if b.get("partner_seq") and b.get("partner_start") == 1:
            out[b["id"]] = b["partner_seq"]
    return out


def motif_stretches(doc, seqs=None):
    """{sequence sha1: set of 0-based residues inside any motif stretch} for one document."""
    seqs = seqs if seqs is not None else partner_sequences(doc)
    out = {}
    for e in (doc.get("motif_elements_confidence") or {}).values():
        for m in e.get("motifs") or []:
            for c in m["carriers"]:
                s = _stretch((m.get("touching") or {}).get(c))
                if s and c in seqs:
                    out.setdefault(hashlib.sha1(seqs[c].encode()).hexdigest(), set()).update(range(s[0] - 1, s[1]))
    return out


def motif_conservation(motif, seqs, cons, mono, known):
    """The motif's `conservation` field. `seqs` = {prediction: sequence}; `cons` = ConservationTable; `mono` =
    scrims.disorder.MonomerTable; `known` = {sha1: set of motif residues} (the reference leaves them out)."""
    parts = {}
    for c in motif["carriers"]:
        s, seq = _stretch((motif.get("touching") or {}).get(c)), seqs.get(c)
        row = {"masked_share": None, "mammals": None, "vertebrates": None}
        if s and seq:
            t, mo = cons.lookup(seq), mono.lookup(seq)
            if t is not None and mo is not None and s[1] <= len(seq) == len(mo["rsa25"]):
                lo, hi = s
                dis = mo["rsa25"] > CUT
                free = np.ones(len(seq), bool)
                free[list(known.get(hashlib.sha1(seq.encode()).hexdigest(), set()) | set(range(lo - 1, hi)))] = False
                row["masked_share"] = round(float(t["masked"][lo - 1:hi].mean()), 3)
                for d in DEPTHS:
                    row[d] = stretch_scores(t[d], dis, lo, hi, free)
        parts[c] = row

    def med(vals):
        v = [x for x in vals if x is not None]
        return round(statistics.median(v), 4) if v else None
    out = {"source": cons.source, "masked_share": med(p["masked_share"] for p in parts.values())}
    for d in DEPTHS:
        vals = [p[d] for p in parts.values() if p[d] is not None]
        out[d] = {"score": med(v["score"] for v in vals), "percentile": med(v["percentile"] for v in vals),
                  "stretch_jsd": med(v["stretch_jsd"] for v in vals), "n_partners": len(vals)}
    out["partners"] = parts
    return out


def annotate_document(doc, cons, mono, known=None):
    """Add motifs[].conservation to every motif of a website document (in place; returns the document). `known` =
    motif stretches of the whole set (post-pass); None = this document's own motifs."""
    seqs = partner_sequences(doc)
    known = known if known is not None else motif_stretches(doc, seqs)
    for e in (doc.get("motif_elements_confidence") or {}).values():
        for m in e.get("motifs") or []:
            m["conservation"] = motif_conservation(m, seqs, cons, mono, known)
    return doc


def _merge(dicts):
    out = {}
    for d in dicts:
        for k, v in d.items():
            out.setdefault(k, set()).update(v)
    return out


def _pass1(path):
    return motif_stretches(json.loads(Path(path).read_text()))


_G = {}


def _init(tracks, monomers, known):
    from scrims.disorder import MonomerTable
    _G.update(cons=ConservationTable(tracks), mono=MonomerTable(monomers), known=known)


def _pass2(args):
    src, dst = args
    doc = json.loads(Path(src).read_text())
    annotate_document(doc, _G["cons"], _G["mono"], _G["known"])
    Path(dst).write_text(json.dumps(doc, separators=(",", ":")))
    return sum(len(e.get("motifs") or []) for e in (doc.get("motif_elements_confidence") or {}).values())


def main():
    from multiprocessing import Pool
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("docs_in"); ap.add_argument("docs_out")
    ap.add_argument("--tracks", required=True); ap.add_argument("--monomers", required=True)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    src, dst = Path(a.docs_in), Path(a.docs_out)
    if src.resolve() == dst.resolve():
        raise SystemExit("docs_out must differ from docs_in (the post-pass never overwrites its input)")
    dst.mkdir(parents=True, exist_ok=True)
    files = sorted(src.glob("*.json"))
    with Pool(a.workers) as p:
        known = _merge(p.imap_unordered(_pass1, files, chunksize=16))
    print("pass 1:", len(files), "documents,", len(known), "partner proteins with motif stretches", flush=True)
    with Pool(a.workers, initializer=_init, initargs=(a.tracks, a.monomers, known)) as p:
        n = sum(p.imap_unordered(_pass2, [(f, dst / f.name) for f in files], chunksize=8))
    print("pass 2:", len(files), "documents,", n, "motifs annotated ->", dst)


if __name__ == "__main__":
    main()
