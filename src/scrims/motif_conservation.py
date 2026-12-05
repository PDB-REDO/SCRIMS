"""
Conservation of each motif (redesigned 2026-12-04 with the user; viz_int MEMORY.md "Conservation definition CONFIRMED"
and the entries before it). Annotation only: never used by the motif engine's statistics, the tiers or any filter.
Replaces the 2026-12-02 version (JSD stretch score against the rest of the protein, mammals + vertebrates).

Purpose: describe how conserved each motif is. Absolute (no reference), VERTEBRATES only, one number per motif.

Inputs
  ENTROPY TRACK (viz_int results/proteome_motifs_20261125/scripts/p25_entropy_track.py; human:
  /AF3-dimer/results/viz_analysis/omicMSA/tracks_entropy): per human protein, found by its exact sequence, per residue
  `entropy` = 1 - H / log2(20) over the vertebrate genomes that have a residue there (1 = one amino acid in every
  genome, 0 = all 20 equally; no weighting) and `coverage` = share of genomes with a residue.
  GENOME RESIDUES (`extract` below, one streaming pass over protein_omicMSAs.tar.gz, Zhang et al. Science 2025): for
  each needed protein, the residue of every vertebrate genome (GCA accession) at the needed positions.

Per residue   entropy when coverage >= MIN_COVER (0.5), else None ("too few orthologs"). Given for every residue of
              each partner's profile row (scrims.motif_profile: main site, lo..hi) and for the bait pocket (the motif's
              bait positions).
Per partner   CO-CONSERVATION (clear motifs only: they have a consensus, hence DEFINING positions = the profile columns
              with a consensus letter, `consensus_columns`). Over the vertebrate genomes with orthologs of both the bait
              and the partner:
                motif kept   at >= KEEP_SHARE (90 %) of the defining positions the genome has the partner's OWN human residue or a similar one
                             (BLOSUM62 >= 1, scrims.motif_profile.SIMILAR, the consensus-bracket rule)
                pocket kept  at >= KEEP_SHARE (90 %) of the pocket residues (all the motif's bait positions) the
                             genome has the human bait's residue or a similar one
                90 % (user 2026-12-04, option A): with all-or-nothing a 40-residue pocket was lost on one change
                (median 0.21 for pockets > 20 vs 0.86 for <= 5); up to 9 positions 90 % still means every position
                positions without a per-residue value (coverage < MIN_COVER) are left out of both tests (2026-12-04)
                a genome lacking the whole motif region or the whole pocket is left out; a partial gap = not kept
              value = share of the remaining genomes with both kept; fewer than MIN_COVER of the bait's vertebrate
              genomes remaining -> "too few orthologs" (no value).
Per motif     co_conservation = mean over the partners with a value; n_partners (with a value), n_too_few.

Field motifs[].conservation:
  {source, depth: "vertebrates", co_conservation, n_partners, n_too_few,
   pocket: {positions, entropy},
   partners: {id: {co_conservation, n_genomes, too_few, rows: [{lo, hi, reversed, entropy}]}}}

Same code as viz_int.motif_conservation (keep them identical). In SCRIMS it runs inside `scrims run --conservation
TRACK_DIR --orthologs ARCHIVE`; the document post-pass at the end (main) is for the viz_int website documents.

    python -m scrims.motif_conservation DOCS_IN DOCS_OUT --tracks TRACK_DIR --archive ARCHIVE --genomes GENOME_DIR
        [--workers N]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import tarfile
from pathlib import Path

import numpy as np

MIN_COVER = 0.5
KEEP_SHARE = 0.9                                         # a side is kept when >= 90 % of its positions are kept
NONVERT = {"Ascidiacea", "Appendicularia", "Thaliacea", "Leptocardii"}
DEPTH = "vertebrates"


def _similar():
    from scrims.motif_profile import SIMILAR
    return SIMILAR


class EntropyTable:
    """Read side of the p25 entropy track: per-residue entropy + coverage of a protein found by its exact sequence."""

    def __init__(self, table_dir):
        self.dir = Path(table_dir)
        meta = json.loads((self.dir / "meta.json").read_text())
        self.source = f"omicMSA vertebrate entropy ({meta.get('source', '').split(';')[0].strip()}; table {self.dir.name})"
        self.by_sha = {}
        for ln in (self.dir / "index.tsv").read_text().splitlines()[1:]:
            f = ln.split("\t")
            self.by_sha.setdefault(f[2], f[0])
        self._cache = {}

    def uniprot(self, seq):
        return self.by_sha.get(hashlib.sha1(seq.encode()).hexdigest()) if seq else None

    def lookup(self, seq):
        u = self.uniprot(seq)
        if u is None:
            return None
        if u not in self._cache:
            z = np.load(self.dir / f"{u}.npz")
            self._cache[u] = {"uniprot": u, "entropy": z["entropy"], "coverage": z["coverage"]}
        return self._cache[u]


def residue_value(t, pos):
    """Entropy at 1-based `pos` of track `t`, or None (outside, no residue, or coverage < MIN_COVER)."""
    if t is None or not 1 <= pos <= len(t["entropy"]):
        return None
    e, c = float(t["entropy"][pos - 1]), float(t["coverage"][pos - 1])
    return None if np.isnan(e) or c < MIN_COVER else round(e, 3)


# ------------------------------------------------------------------------------------------- genome residues
class GenomeStore:
    """Per protein: {accession: residues at `positions`}, written by `extract` (GENOME_DIR/<UniProt>.npz)."""

    def __init__(self, store_dir):
        self.dir = Path(store_dir)
        self._cache = {}

    def has(self, u):
        return (self.dir / f"{u}.npz").exists()

    def load(self, u):
        if u not in self._cache:
            f = self.dir / f"{u}.npz"
            if not f.exists():
                self._cache[u] = None
            else:
                z = np.load(f)
                pos = [int(x) for x in z["positions"]]
                self._cache[u] = ({p: i for i, p in enumerate(pos)},
                                  dict(zip((str(a) for a in z["acc"]), (str(r) for r in z["res"]))))
        return self._cache[u]

    def at(self, u, positions):
        """{accession: residues at `positions`} or None when the protein or a position was not extracted."""
        got = self.load(u)
        if got is None or any(p not in got[0] for p in positions):
            return None
        idx = [got[0][p] for p in positions]
        return {a: "".join(r[i] for i in idx) for a, r in got[1].items()}


def _vertebrate_rows(text):
    name, recs = None, []
    for ln in text.splitlines():
        if ln.startswith(">"):
            name = ln[1:].strip()
        elif name is not None:
            recs.append((name, ln.strip())); name = None
    query = next(s for n, s in recs if n == "query")
    rows = []
    for n, s in recs:
        if n in ("mask", "query"):
            continue
        acc, tax = (n.split(" ", 1) + [""])[:2]
        t = (tax.split(":") + [""] * 5)[:5]
        if t[4] == "Chordata" and t[3] not in NONVERT:
            s = "".join(c for c in s if not c.islower())
            if len(s) == len(query):
                rows.append((acc, s))
    return query, rows


def _extract_one(a):
    u, data, positions, out_dir = a
    try:
        query, rows = _vertebrate_rows(data.decode())
        pos = [p for p in sorted(positions) if 1 <= p <= len(query)]
        np.savez_compressed(Path(out_dir) / f"{u}.npz", positions=np.array(pos, np.int32),
                            acc=np.array([a for a, _ in rows]), res=np.array(["".join(s[p - 1] for p in pos)
                                                                             for _, s in rows]))
        return u, None
    except Exception as e:                               # one bad file never stops the run
        return u, f"{type(e).__name__}: {e}"[:200]


def extract(archive, needed, out_dir, workers=8):
    """One streaming pass over the omicMSA archive: for every protein in `needed` ({UniProt: positions}) not yet in
    `out_dir`, the vertebrate genomes' residues at those positions -> out_dir/<UniProt>.npz. Returns {UniProt: error}."""
    from multiprocessing import Pool
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)

    def have(u, p):                                      # a stored file counts only if it holds every needed position
        f = out / f"{u}.npz"
        return f.exists() and set(p) <= {int(x) for x in np.load(f)["positions"]}
    todo = {u: p for u, p in needed.items() if p and not have(u, p)}
    errors, batch = {}, []
    if not todo:
        return errors
    with Pool(workers) as pool, tarfile.open(archive, mode="r|gz") as tar:
        def flush():
            for u, e in pool.map(_extract_one, batch):
                if e:
                    errors[u] = e
            batch.clear()
        left = set(todo)
        for m in tar:
            u = Path(m.name).stem
            if m.isfile() and m.name.endswith(".a3m") and u in left:
                batch.append((u, tar.extractfile(m).read(), todo[u], str(out)))
                left.discard(u)
                if len(batch) >= 4 * workers:
                    flush()
                if not left:
                    break
        if batch:
            flush()
    return errors


# ------------------------------------------------------------------------------------------- per motif
def defining_positions(profile):
    """{partner: sorted partner residues at the profile's consensus columns} (all pieces), from the aligned rows."""
    out = {}
    for pc in (profile or {}).get("pieces") or []:
        mark = pc.get("consensus_columns") or ""
        for r in pc["rows"]:
            res = list(range(r["lo"], r["hi"] + 1))
            if r["reversed"]:
                res = res[::-1]
            k = 0
            for j, ch in enumerate(r["aligned"]):
                if ch == "-":
                    continue
                if j < len(mark) and mark[j] == "*" and k < len(res):
                    out.setdefault(r["id"], set()).add(res[k])
                k += 1
    return {c: sorted(v) for c, v in out.items()}


def needed_positions(motif, seqs, bait_seq, ent):
    """{UniProt: positions} the co-conservation of this motif needs (empty unless the motif is clear)."""
    pf = motif.get("profile") or {}
    if not pf.get("clear"):
        return {}
    b = ent.uniprot(bait_seq)
    if b is None:
        return {}
    out = {b: set(int(x) for x in motif["positions"])}
    for c, pos in defining_positions(pf).items():
        u = ent.uniprot(seqs.get(c))
        if u is not None:
            out.setdefault(u, set()).update(pos)
    return out


def _kept(human, got, sim):
    """None = region absent (only gaps / X); True / False = >= KEEP_SHARE of the positions identical-or-similar to
    human (a gap = not)."""
    if got is None or all(c in "-X" for c in got):
        return None
    ok = sum(c not in "-X" and (c == h or (c + h if c < h else h + c) in sim) for c, h in zip(got, human))
    return ok >= KEEP_SHARE * len(human) - 1e-9


def co_conservation(bait_seq, pocket, seq, pos, ent, store, sim):
    """(value or None, n_genomes, too_few) for one partner."""
    if not pos:                                          # no defining position in this partner's rows: not applicable
        return None, 0, None
    b, u = ent.uniprot(bait_seq), ent.uniprot(seq)
    if b is None or u is None:                           # no ortholog alignment for the bait or the partner
        return None, 0, True
    # positions without a per-residue value (coverage < MIN_COVER) are left out of the test: one end residue that
    # almost no ortholog covers must not make every genome "not kept" (user 2026-12-04, option A; e.g. UBB C229)
    tb, tp = ent.lookup(bait_seq), ent.lookup(seq)
    pocket = [p for p in pocket if residue_value(tb, p) is not None]
    pos = [p for p in pos if residue_value(tp, p) is not None]
    if not pocket or not pos:                            # nothing covered enough on one side: too few orthologs
        return None, 0, True
    gb, gp = store.at(b, pocket), store.at(u, pos)
    if not gb or gp is None:
        return None, 0, True
    hb = "".join(bait_seq[p - 1] for p in pocket)
    hp = "".join(seq[p - 1] for p in pos)
    vals = []
    for acc, rb in gb.items():
        kb, kp = _kept(hb, rb, sim), _kept(hp, gp.get(acc), sim)
        if kb is not None and kp is not None:
            vals.append(kb and kp)
    if len(vals) < MIN_COVER * len(gb):
        return None, len(vals), True
    return round(sum(vals) / len(vals), 4), len(vals), False


def motif_conservation(motif, seqs, bait_seq, ent, store=None):
    """The motif's `conservation` field. `motif` needs carriers, positions (bait) and profile; `seqs` = {partner:
    full sequence}; `bait_seq` = the bait's full sequence (positions are 1-based on it); `ent` = EntropyTable; `store` =
    GenomeStore (None: per-residue values only)."""
    sim = _similar()
    pf = motif.get("profile") or {}
    pocket = [int(x) for x in motif["positions"]]
    tb = ent.lookup(bait_seq) if bait_seq else None
    rows_of = {}
    for pc in pf.get("pieces") or []:
        for r in pc["rows"]:
            rows_of.setdefault(r["id"], []).append(r)
    dpos = defining_positions(pf) if pf.get("clear") else {}
    parts = {}
    for c in motif["carriers"]:
        seq = seqs.get(c)
        t = ent.lookup(seq) if seq else None
        rows = [{"lo": r["lo"], "hi": r["hi"], "reversed": r["reversed"],
                 "entropy": [residue_value(t, x) for x in range(r["lo"], r["hi"] + 1)]} for r in rows_of.get(c, [])]
        row = {"co_conservation": None, "n_genomes": None, "too_few": None, "rows": rows}
        if pf.get("clear") and store is not None and seq:
            v, n, few = co_conservation(bait_seq, pocket, seq, dpos.get(c, []), ent, store, sim)
            row.update(co_conservation=v, n_genomes=n, too_few=few)
        parts[c] = row
    vals = [p["co_conservation"] for p in parts.values() if p["co_conservation"] is not None]
    return {"source": ent.source, "depth": DEPTH,
            "co_conservation": round(statistics.mean(vals), 4) if vals else None,
            "n_partners": len(vals), "n_too_few": sum(1 for p in parts.values() if p["too_few"]),
            "pocket": {"positions": pocket, "entropy": [residue_value(tb, x) for x in pocket]},
            "partners": parts}


# ------------------------------------------------------------------------------------------- website documents
def partner_sequences(doc):
    """{prediction: full partner sequence} from heatmap_confidence.binders (only when numbered from residue 1)."""
    out = {}
    for b in (doc.get("heatmap_confidence") or {}).get("binders") or []:
        if b.get("partner_seq") and b.get("partner_start") == 1:
            out[b["id"]] = b["partner_seq"]
    return out


def _motifs(doc):
    for e in (doc.get("motif_elements_confidence") or {}).values():
        yield from e.get("motifs") or []


def document_needs(doc, ent):
    seqs, out = partner_sequences(doc), {}
    for m in _motifs(doc):
        for u, p in needed_positions(m, seqs, doc.get("sequence"), ent).items():
            out.setdefault(u, set()).update(p)
    return out


def annotate_document(doc, ent, store=None):
    """Replace motifs[].conservation on every motif of a website document (in place; returns the document)."""
    seqs = partner_sequences(doc)
    for m in _motifs(doc):
        m["conservation"] = motif_conservation(m, seqs, doc.get("sequence"), ent, store)
    return doc


_G = {}


def _init(tracks, genomes):
    _G.update(ent=EntropyTable(tracks), store=GenomeStore(genomes))


def _pass1(path):
    return document_needs(json.loads(Path(path).read_text()), _G["ent"])


def _pass2(args):
    src, dst = args
    doc = json.loads(Path(src).read_text())
    annotate_document(doc, _G["ent"], _G["store"])
    Path(dst).write_text(json.dumps(doc, separators=(",", ":")))
    return sum(1 for _ in _motifs(doc))


def main():
    from multiprocessing import Pool
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("docs_in"); ap.add_argument("docs_out")
    ap.add_argument("--tracks", required=True); ap.add_argument("--archive", required=True)
    ap.add_argument("--genomes", required=True, help="genome-residue store (built here when missing)")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    src, dst = Path(a.docs_in), Path(a.docs_out)
    if src.resolve() == dst.resolve():
        raise SystemExit("DOCS_OUT must differ from DOCS_IN (the input is never overwritten)")
    dst.mkdir(parents=True, exist_ok=True)
    files = sorted(src.glob("*.json"))
    with Pool(a.workers, initializer=_init, initargs=(a.tracks, a.genomes)) as pool:
        needed = {}
        for d in pool.imap_unordered(_pass1, files, chunksize=16):
            for u, p in d.items():
                needed.setdefault(u, set()).update(p)
    print(f"pass 1: {len(files)} documents, {len(needed)} proteins need genome residues", flush=True)
    errors = extract(a.archive, needed, a.genomes, a.workers)
    store = GenomeStore(a.genomes)
    missing = sorted(u for u in needed if not store.has(u))
    print(f"extract: {len(needed) - len(missing)} proteins in {a.genomes}; {len(missing)} not in the archive"
          f"{'' if not errors else f'; {len(errors)} errors, e.g. ' + str(list(errors.items())[:3])}", flush=True)
    with Pool(a.workers, initializer=_init, initargs=(a.tracks, a.genomes)) as pool:
        n = sum(pool.imap_unordered(_pass2, [(f, dst / f.name) for f in files], chunksize=16))
    print(f"pass 2: {len(files)} documents, {n} motifs annotated -> {dst}")


if __name__ == "__main__":
    main()
