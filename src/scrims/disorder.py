"""
Linear motif or domain-like: is each partner's motif stretch disordered in the partner's OWN (monomer) model?

Added 2026-12-02 (viz_int user decisions; viz_int MEMORY.md 2026-12-02). Calibrated on the 7,012 motifs of the human
proteome screen (viz_int results/proteome_motifs_20261125): partners disordered by this rule carry bait-consistent
ELM instances at 9.9x chance; a motif labelled "linear" is 22x enriched over the rest and holds 98.4 % of the ELM
hits; "mixed" motifs are at chance (0.95x).

Per residue (the AlphaFold-disorder rule of Piovesan, Monzon & Tosatto, Protein Sci 2022, which MobiDB uses as
`prediction-disorder-alphafold`):
  rsa     DSSP accessibility / maximum accessibility (Sander scale = Biopython DSSP's default), not capped
  rsa25   rsa averaged over 25 residues (numpy 'reflect' padding at the chain ends)
  disordered  rsa25 > 0.581
in the partner's MONOMER model (e.g. its AlphaFold DB entry), never in the complex: the bait covers the stretch in the
complex and hides its disorder (viz_int pilot, 1,000 partners: complex kappa 0.24 vs MobiDB; partner cut out of the
complex 0.68; AlphaFold DB v6 monomer with this code 0.967, 99.8 % of residues called as MobiDB calls them).

Per partner of a motif: stretch = first..last partner residue touching the motif's bait positions; DISORDERED when
>= half of its residues are; `score` = mean rsa25 over the stretch (enrichment rises with it); `span` = stretch length;
`pieces` = runs of touching residues split at gaps > 3.
Per motif, over the partners with monomer data:
  "linear"        >= half disordered
  "mixed"         some, but fewer than half (shown; not a linear-motif candidate)
  "domain-like"   none
  "too few partners with data"   < MIN_DATA partners have monomer data
  "no data"       none has
  "not computed"  no monomer table was given
The monomer of a partner is found by its exact sequence (the partner chain's residues 1..L must equal the monomer's
sequence); fragmented entries (AlphaFold DB F2, F3 ... for very long proteins) are left out.

Monomer table = one-off DSSP over a folder of monomer models: `build_monomer_table` (CLI `scrims monomers`).
"""

from __future__ import annotations

import gzip
import hashlib
import json
import re
import tempfile
from pathlib import Path

import numpy as np

from scrims.motifs import mkdssp_lines

SANDER = {"ALA": 106.0, "ARG": 248.0, "ASN": 157.0, "ASP": 163.0, "CYS": 135.0, "GLN": 198.0, "GLU": 194.0,
          "GLY": 84.0, "HIS": 184.0, "ILE": 169.0, "LEU": 164.0, "LYS": 205.0, "MET": 188.0, "PHE": 197.0,
          "PRO": 136.0, "SER": 130.0, "THR": 142.0, "TRP": 227.0, "TYR": 222.0, "VAL": 142.0}
ONE_TO_THREE = {"A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS", "Q": "GLN", "E": "GLU", "G": "GLY",
                "H": "HIS", "I": "ILE", "L": "LEU", "K": "LYS", "M": "MET", "F": "PHE", "P": "PRO", "S": "SER",
                "T": "THR", "W": "TRP", "Y": "TYR", "V": "VAL"}
WIN, CUT, MIN_DATA, PIECE_GAP = 25, 0.581, 3, 3
LABELS = ("linear", "mixed", "domain-like", "too few partners with data", "no data", "not computed")


# ----------------------------------------------------------------------------------------- per residue
def smooth(values, w=WIN):
    """AlphaFold-disorder moving average: numpy 'reflect' padding by (w-1)//2, 'valid' convolution. Missing values
    (non-standard residues) take the chain mean first."""
    x = np.array([np.nan if v is None else v for v in values], float)
    if np.isnan(x).all():
        return x
    x[np.isnan(x)] = np.nanmean(x)
    h = (w - 1) // 2
    if len(x) <= h:                                  # 'reflect' needs a chain longer than the pad
        return np.full(len(x), x.mean())
    return np.convolve(np.pad(x, (h, h), "reflect"), np.ones(2 * h + 1) / (2 * h + 1), "valid")


def _read_text(path):
    path = Path(path)
    return gzip.open(path, "rt").read() if path.suffix == ".gz" else path.read_text()


def monomer_residues(model_path):
    """(sequence, rsa, plddt, ss) of a single-chain model; rsa from mkdssp 4.x (classic output) / Sander max ASA,
    plddt = CA B-factor / 100 (AlphaFold models). None if mkdssp fails or the model has more than one chain."""
    text = _read_text(model_path)
    with tempfile.TemporaryDirectory() as td:
        f = Path(td) / "m.cif"
        f.write_text(text)
        lines = mkdssp_lines(f)
    if lines is None:
        return None
    k = next(i for i, l in enumerate(lines) if l.startswith("  #  RESIDUE"))
    res = {}
    chains = set()
    for l in lines[k + 1:]:
        if l[13] == "!":
            continue
        chains.add(l[11])
        aa, acc, ss = l[13], int(l[34:38]), l[16]
        mx = SANDER.get(ONE_TO_THREE.get(aa, ""))
        res[int(l[5:10])] = (aa, acc / mx if mx else None, "H" if ss in "HGI" else "E" if ss in "EB" else "C")
    if len(chains) != 1 or not res:
        return None
    plddt, cols = {}, []
    for ln in text.splitlines():
        if ln.startswith("_atom_site."):
            cols.append(ln.strip().split(".", 1)[1])
        elif cols and ln.startswith("ATOM"):
            t = ln.split()
            if t[cols.index("label_atom_id")] == "CA":
                plddt[int(t[cols.index("auth_seq_id")])] = float(t[cols.index("B_iso_or_equiv")]) / 100
        elif plddt and not ln.startswith(("ATOM", "HETATM")):
            break
    nums = sorted(res)
    if nums != list(range(1, len(nums) + 1)):         # residues must be numbered 1..L (AlphaFold DB is)
        return None
    seq = "".join(res[i][0] for i in nums)
    return seq, [res[i][1] for i in nums], [plddt.get(i) for i in nums], "".join(res[i][2] for i in nums)


# ----------------------------------------------------------------------------------------- the table
def _entry_of(path):
    m = re.match(r"(AF-(.+?)-F(\d+))-model_v(\d+)\.cif(\.gz)?$", Path(path).name)
    return (m.group(1), m.group(2), int(m.group(3)), int(m.group(4))) if m else None


def _one_monomer(args):
    path, out_dir = args
    e = _entry_of(path)
    try:
        r = monomer_residues(path)
    except Exception as x:                           # one bad file never stops the table
        return {"entry": e[0], "error": f"{type(x).__name__}: {x}"[:200]}
    if r is None:
        return {"entry": e[0], "error": "mkdssp failed or not a single chain numbered 1..L"}
    seq, rsa, plddt, ss = r
    np.savez_compressed(Path(out_dir) / f"{e[0]}.npz", rsa=np.array([np.nan if v is None else v for v in rsa], "f4"),
                        rsa25=smooth(rsa).astype("f4"), plddt=np.array([np.nan if v is None else v for v in plddt], "f4"),
                        ss=np.array(ss))
    return {"entry": e[0], "uniprot": e[1], "length": len(seq), "sha1": hashlib.sha1(seq.encode()).hexdigest(),
            "error": None}


def build_monomer_table(model_dir, out_dir, workers=8, source=""):
    """DSSP once over every single-fragment AlphaFold DB model in `model_dir` (AF-<acc>-F1-model_v<N>.cif[.gz]; an
    accession with an F2 is fragmented and left out) -> `out_dir`/<entry>.npz (rsa, rsa25, plddt, ss) +
    `out_dir`/index.tsv (entry, uniprot, length, sha1 of the sequence) + meta.json (source, counts, rule)."""
    from multiprocessing import Pool
    import subprocess
    model_dir, out_dir = Path(model_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in model_dir.iterdir() if _entry_of(p))
    frag = {_entry_of(p)[1] for p in files if _entry_of(p)[2] > 1}
    todo = [(p, out_dir) for p in files if _entry_of(p)[2] == 1 and _entry_of(p)[1] not in frag]
    rows = []
    with Pool(workers) as pool:
        for r in pool.imap_unordered(_one_monomer, todo, chunksize=8):
            rows.append(r)
    ok = sorted((r for r in rows if not r["error"]), key=lambda r: r["entry"])
    with open(out_dir / "index.tsv", "w") as fh:
        fh.write("entry\tuniprot\tlength\tsha1\n")
        for r in ok:
            fh.write(f"{r['entry']}\t{r['uniprot']}\t{r['length']}\t{r['sha1']}\n")
    ver = subprocess.run(["mkdssp", "--version"], capture_output=True, text=True).stdout.strip().splitlines()
    meta = {"source": source or str(model_dir), "models": len(files), "fragmented_accessions_left_out": len(frag),
            "entries": len(ok), "errors": [r for r in rows if r["error"]][:50], "n_errors": sum(1 for r in rows if r["error"]),
            "mkdssp": ver[0] if ver else None, "rule": {"window": WIN, "cut": CUT, "max_asa": "Sander"}}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1))
    return meta


class MonomerTable:
    """Read side of `build_monomer_table`: per-residue arrays of a partner found by its exact sequence."""

    def __init__(self, table_dir):
        self.dir = Path(table_dir)
        self.meta = json.loads((self.dir / "meta.json").read_text())
        self.by_sha = {}
        for ln in (self.dir / "index.tsv").read_text().splitlines()[1:]:
            entry, uni, length, sha = ln.split("\t")
            self.by_sha.setdefault(sha, entry)
        self._cache = {}

    def source(self):
        return f"{self.meta.get('source')} ({self.meta.get('mkdssp')})"

    def lookup(self, seq):
        """{'entry', 'rsa25', 'plddt'} for an exact sequence, or None."""
        entry = self.by_sha.get(hashlib.sha1(seq.encode()).hexdigest())
        if entry is None:
            return None
        if entry not in self._cache:
            z = np.load(self.dir / f"{entry}.npz")
            self._cache[entry] = {"entry": entry, "rsa25": z["rsa25"], "plddt": z["plddt"]}
        return self._cache[entry]


# ----------------------------------------------------------------------------------------- per motif
def _pieces(res):
    return 1 + sum(1 for a, b in zip(res, res[1:]) if b - a > PIECE_GAP) if res else 0


def classify_motif(carriers, touching, partner_seq, table):
    """The motif's `kind`: {label, n_partners_disordered, n_partners_with_data, source, partners: {prediction:
    {disordered, score, span, pieces} | {span, pieces} without monomer data}}.
    `touching` = {carrier: {bait position: [partner residues]}} over the motif's positions; `partner_seq` =
    {carrier: one-letter sequence of the partner chain, residues 1..L} (None when its numbering is not 1..L)."""
    parts, n_dis, n_data = {}, 0, 0
    for c in carriers:
        res = sorted({int(r) for rs in (touching.get(c) or {}).values() for r in rs})
        if not res:
            continue
        lo, hi = res[0], res[-1]
        row = {"span": hi - lo + 1, "pieces": _pieces(res)}
        mono = table.lookup(partner_seq[c]) if table is not None and partner_seq.get(c) else None
        if mono is not None and hi <= len(mono["rsa25"]):
            v = mono["rsa25"][lo - 1:hi]
            row["score"] = round(float(np.mean(v)), 3)
            row["disordered"] = bool(np.mean(v > CUT) >= 0.5)
            n_data += 1; n_dis += row["disordered"]
        parts[c] = row
    if table is None:
        label = "not computed"
    elif n_data == 0:
        label = "no data"
    elif n_data < MIN_DATA:
        label = "too few partners with data"
    else:
        label = "linear" if n_dis / n_data >= 0.5 else "mixed" if n_dis else "domain-like"
    return {"label": label, "n_partners_disordered": n_dis, "n_partners_with_data": n_data,
            "source": table.source() if table is not None else None, "partners": parts}


def partner_sequence(int_seq_one):
    """One-letter sequence of a partner chain {residue: one-letter}, or None unless numbered 1..L."""
    nums = sorted(int_seq_one)
    if not nums or nums != list(range(1, len(nums) + 1)):
        return None
    return "".join(int_seq_one[i] for i in nums)
