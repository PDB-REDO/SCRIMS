"""
Machine-readable output: one JSON document per screen (`scrims.json`) holding
everything the figures and the HTML report are drawn from, plus flat TSV tables.

Schema "scrims/1" (top-level keys):
  schema, scrims_version
  screen        {name, dir, source, single_pair, n_predictions, skipped: {prediction: reason}}
  bait          {sequence, length, identity, chain_ids: {prediction: chain}}
  params        every parameter the run used
  predictions   [{id, row, binder, identity}]  -- `row` indexes the matrix; identity =
                {uniprot, entry_name, gene, organism, description} from the model header, or null
  matrix        {residues, row_order, pae, signal}: pae = raw min-PAE in A (2 decimals,
                null = no contact; all null on the AlphaBridge source), signal =
                1/(1+(PAE/d0)^2) in (0, 1], 0 = no contact (4 decimals); row_order = the
                display order of the BINDER rows (>= 1 contact), clustered among themselves
                as on the website (indices into rows; non-binders are not listed)
  tracks        {summed_signal: per residue (what recurrence tests), rmsf: {residues, values}}
  sites         one per called site, as sites.tsv
  interfaces    [{id, significant, segments, residues, n_patches, channels,
                  partners: [{id, interactor, identity, ranges: [[start, end, tier, letters]],
                              n_high, n_medium, n_low, bait_residues, n_pairs, best_pae,
                              median_pae, pairs: [[bait residue, partner residue, PAE]]}]
                  | null (no pairwise PAE: unknown, not empty); pairs = the confident pairs behind n_pairs,
                  as pairs.tsv (2026-12-01),
                  motif: null (no partner touches it, or the engine did not run) |
                         {panel1: [{pos, n_partners, agree, q, letters}],
                          (letters = share of partner residues at the bait residue; every partner counts
                           once -- no partner grouping since 2026-12-02)
                          elements: [{positions, q, letters, orientation, consistency,
                                      carriers: [{id, residues, map}]}],
                          motifs: [{id, elements, positions, carriers, bipartite,
                                    linked_by, touching, candidates: [{elm, name, tier,
                                    n_partners_matched, expected, p, domain, matches}],
                                    kind, paralogs, conservation, profile}],
                          (candidates = known ELM classes its partners match beyond chance,
                           scrims.motif_candidates; [] = none suggested;
                           kind = linear / multipartite / mixed / domain-like from the partners' monomer
                           models, scrims.disorder; paralogs = which partners are related, scrims.paralogs;
                           profile = anchored partner-side alignment, 0-1 score, clear (BH across the run's
                           motifs against scrambled versions) and consensus, scrims.motif_profile;
                           conservation = vertebrate conservation, scrims.motif_conservation (2026-12-04):
                           per-residue entropy of the partner rows and the bait pocket, and the co-conservation
                           of motif and pocket in the same genome, with --conservation [--orthologs])
                          motif_relations: [{a, b, relation, shared_positions, n_shared_partners,
                                             exclusive, q_dep, status}],
                          bipartite, alternative, control: {false_elements, false_columns},
                          partners_used, partners_total,
                          alignments: {motif id: scrims.motif_align.align_motif(...)}}}]
  motif_engine  {engine, params} | null

The per-interface `motif` block has the shape of the companion website's
`motif_elements_confidence` entries (viz_int webexport, schema 0.9), without its
website-only fields, so the same reading applies to both.
"""

from __future__ import annotations

import csv
import json
import math

import numpy as np

from scrims.motif_candidates import motif_candidates, parse_domains

SCHEMA = "scrims/1"


def _f(x, nd=None):
    if x is None:
        return None
    x = float(x)
    if not math.isfinite(x):
        return None
    return round(x, nd) if nd is not None else x


def _touching(touch, m, S2):
    """{carrier: {bait position: sorted partner residues touching it}} over motif m's bait positions, for every carrier
    of m's elements (viz_int 2026-10-08: keyed by bait position for the binding sub-groups)."""
    pos = {int(x) for x in m["positions"]}
    cars = sorted({pr for i in m["elements"] for pr in S2["elements"][i]["residues"]} | set(m["carriers"]))
    return {c: {str(b): sorted(int(r) for r in rs) for b, rs in sorted((touch.get(c) or {}).items()) if int(b) in pos and rs}
            for c in cars}


def _motif_block(r, seed=None, int_seq=None, bait_domains=frozenset()):
    """One interface's engine result in the website's 0.9 entry shape (viz_int
    webexport._motif_elements_confidence, minus gene/uniprot/cif per carrier)."""
    S2 = r["panel2"]["shuffle"]
    els = []
    for el in S2["elements"]:
        els.append({"positions": [int(x) for x in el["positions"]],
                    "q": _f(el["q"]), "letters": el["letters"], "orientation": el["orientation"],
                    "consistency": _f(el["consistency"]),
                    "carriers": [{"id": pr,
                                  "residues": [int(x) for x in el["residues"][pr]],
                                  "map": {str(k): int(v) for k, v in el["map"][pr].items()}}
                                 for pr in sorted(el["residues"])]})

    def pair_rows(rows, qk):
        return [{"a": int(x["a"]), "b": int(x["b"]), "n_shared_partners": int(x["n_shared_partners"]), "q": _f(x[qk]),
                 "linkers": [[o, int(n)] for o, n in x["linkers"]],
                 **({"fixed_linker": bool(x["fixed_linker"])} if "fixed_linker" in x else {})}
                for x in rows]
    return {
        "panel1": [{"pos": int(c["pos"]), "n_partners": int(c["n_partners"]), "agree": _f(c["agree"]),
                    "q": _f((c["q"] or {}).get("shuffle")), "letters": c["letters"]} for c in r["panel1"]],
        "elements": els,
        "motifs": [{"id": m["id"], "elements": [int(x) for x in m["elements"]],
                    "positions": [int(x) for x in m["positions"]],
                    "carriers": list(m["carriers"]), "bipartite": bool(m["bipartite"]),
                    "linked_by": list(m.get("linked_by", [])),
                    # every carrier residue touching the motif's bait positions (display only; viz_int 2026-10-07)
                    **({"touching": _touching(r["touch"], m, S2)} if "touch" in r else {}),
                    # known ELM class its partners match beyond chance (viz_int IMPROVEMENTS #41; 2026-10-12)
                    **({"candidates": motif_candidates(seed, r["_iface"], m, S2["elements"], r.get("touch") or {},
                                                       int_seq, bait_domains)} if int_seq else {}),
                    # 2026-12-02: linear / mixed / domain-like (scrims.disorder) and related partners (scrims.paralogs)
                    **({"kind": m["kind"]} if "kind" in m else {}),
                    **({"paralogs": m["paralogs"]} if "paralogs" in m else {}),
                    **({"conservation": m["conservation"]} if "conservation" in m else {}),
                    # 2026-12-04: partner-side profile -- anchored alignment, score, clear, consensus (scrims.motif_profile)
                    **({"profile": m["profile"]} if "profile" in m else {})}
                   for m in S2.get("motifs", [])],
        "motif_relations": [{"a": x["a"], "b": x["b"], "relation": x["relation"],
                             "shared_positions": [int(y) for y in x["shared_positions"]],
                             "n_shared_partners": int(x["n_shared_partners"]), "exclusive": bool(x["exclusive"]), "q_dep": _f(x["q_dep"]),
                             "status": x.get("status", "unresolved")} for x in S2.get("motif_relations", [])],
        "bipartite": pair_rows(S2["bipartite"], "q_enr"),
        "alternative": pair_rows(S2["alternative"], "q_dep"),
        "control": {"false_elements": int(r["control"]["elements"]),
                    "false_columns": [int(x) for x in r["control_panel1"]]},
        "partners_used": int(r["partners_used"]), "partners_total": int(r["partners_total"]),
    }


def document(res):
    """The `scrims/1` document for one analysed screen (an scrims.Result)."""
    from scrims import __version__
    from scrims.motif_align import align_motif

    # Display order as on the website: binder rows only (>= 1 contact), clustered among themselves.
    from scrims.order import binder_clustering
    b_idx = [k for k, ok in enumerate(res.M_signal.sum(1) > 0) if ok] if res.M_signal.size else []
    row_order = [b_idx[k] for k in binder_clustering(res.M_signal[b_idx])[0]] if b_idx else []
    eng = res.motifs or {}
    seed = (res.bait.get("identity") or {}).get("gene") or res.screen_dir.name
    bait_domains = parse_domains(res.params.get("bait_domains", ""))
    binders = set(res.identities) | {pr for pr, ok in zip(res.preds, res.M_signal.sum(1) > 0) if ok} \
        if res.M_signal.size else set()

    ifaces = []
    for _, row in res.interfaces.iterrows():
        iid = row["interface"]
        anns = res.partners.get(iid) if res.partners else None
        partners = None if anns is None else [
            {"id": a["prediction"], "interactor": a["interactor"], "identity": res.identities.get(a["prediction"]),
             "ranges": a["ranges"], "n_high": a["n_high"], "n_medium": a["n_medium"], "n_low": a["n_low"],
             "bait_residues": a["bait_residues"], "n_pairs": a["n_pairs"],
             "best_pae": _f(a["best_pae"]), "median_pae": _f(a["median_pae"]), "pairs": a["pairs"]} for a in anns]
        r = (eng.get("ifaces") or {}).get(iid)
        motif = None
        if r is not None:
            motif = _motif_block({**r, "_iface": iid}, seed, res.int_seq, bait_domains)
            motif["alignments"] = {m["id"]: align_motif(motif, m, partners) for m in motif["motifs"]}
        ifaces.append({"id": iid, "significant": bool(row["significant"]),
                       "segments": [[int(a), int(b)] for a, b in row["segments"]],
                       "residues": [int(x) for x in row["residues"]], "n_patches": int(row["n_patches"]),
                       "channels": row["channels"], "partners": partners, "motif": motif})

    pae = [[None if not np.isfinite(v) else round(float(v), 2) for v in r] for r in res.M_pae]
    sig = [[round(float(v), 4) for v in r] for r in res.M_signal]
    g_res, g_rmsf = res.rmsf
    return {
        "schema": SCHEMA, "scrims_version": __version__,
        "screen": {"name": res.screen_dir.name, "dir": str(res.screen_dir), "source": res.source,
                   "single_pair": res.single_pair, "n_predictions": len(res.preds), "skipped": res.skipped},
        "bait": {"sequence": res.bait.get("sequence"), "length": int(res.bait["length"]),
                 "identity": res.bait.get("identity"), "chain_ids": res.bait.get("chain_ids", {})},
        "params": {k: (v if not isinstance(v, float) or math.isfinite(v) else None) for k, v in res.params.items()},
        "predictions": [{"id": pr, "row": i, "binder": pr in binders, "identity": res.identities.get(pr)}
                        for i, pr in enumerate(res.preds)],
        "matrix": {"residues": [int(x) for x in res.res_ids], "row_order": [int(x) for x in row_order],
                   "pae": pae, "signal": sig},
        "tracks": {"summed_signal": [round(float(x), 4) for x in res.s_sum],
                   "rmsf": {"residues": [int(x) for x in g_res], "values": [round(float(x), 3) for x in g_rmsf]}},
        "sites": [{k: (_f(v) if isinstance(v, float) else v) for k, v in s.items()} for s in res.sites],
        "interfaces": ifaces,
        "motif_engine": ({"engine": eng.get("engine"), "params": eng.get("params")}
                         if eng else None),
    }


def label(identity, pred):
    """Display name for a partner: its gene, else the UniProt entry name, else the prediction id."""
    if identity:
        return identity.get("gene") or (identity.get("entry_name") or "").split("_")[0] or pred
    return pred


def write_tables(doc, outdir):
    """partners.tsv, pairs.tsv, bait_side.tsv and motifs.tsv from an `scrims/1` document."""
    def tsv(name, header, rows):
        with open(outdir / name, "w", newline="") as fh:
            w = csv.writer(fh, delimiter="\t")
            w.writerow(header)
            w.writerows(rows)
    rows = []
    for i in doc["interfaces"]:
        for a in i["partners"] or []:
            idn = a["identity"] or {}
            rows.append([i["id"], a["id"], label(a["identity"], a["id"]), idn.get("uniprot", ""),
                         a["n_high"], a["n_medium"], a["n_low"], a["best_pae"], a["median_pae"],
                         ";".join(f"{s}-{e}:{t}:{q}" for s, e, t, q in a["ranges"]),
                         ";".join(map(str, a["bait_residues"]))])
    tsv("partners.tsv", ["interface", "prediction", "partner", "uniprot", "n_high", "n_medium", "n_low",
                         "best_pae", "median_pae", "ranges(start-end:tier:sequence)", "bait_residues"], rows)
    # 2026-12-01: one row per confident pair (PAE <= 10 A at the default d0): which bait residue binds which
    # partner residue
    rows = [[i["id"], a["id"], label(a["identity"], a["id"]), b, r, pae]
            for i in doc["interfaces"] for a in i["partners"] or [] for b, r, pae in a["pairs"]]
    tsv("pairs.tsv", ["interface", "prediction", "partner", "bait_residue", "partner_residue", "pae"], rows)
    rows = []
    for i in doc["interfaces"]:
        for c in (i["motif"] or {}).get("panel1", []):
            rows.append([i["id"], c["pos"], doc["bait"]["sequence"][c["pos"] - 1] if doc["bait"]["sequence"] else "",
                         c["n_partners"], "" if c["agree"] is None else c["agree"],
                         "" if c["q"] is None else c["q"],
                         ";".join(f"{a}:{v}" for a, v in sorted(c["letters"].items(), key=lambda kv: -kv[1]))])
    tsv("bait_side.tsv", ["interface", "bait_residue", "bait_aa", "n_partners", "agreement", "q", "partner_letters"], rows)
    rows = []
    for i in doc["interfaces"]:
        m = i["motif"] or {}
        for mo in m.get("motifs", []):
            al = m["alignments"][mo["id"]]
            names = [label(next((p["identity"] for p in i["partners"] or [] if p["id"] == c), None), c)
                     for c in mo["carriers"]]
            # 2026-12-04: score, clear and consensus from the partner-side profile (scrims.motif_profile); the consensus
            # only for clear motifs; score_random = mean score of the scrambled versions, score_bar = the score needed to
            # be clear in this run (clear <=> score > score_bar); co_conservation_vertebrates = share of vertebrate
            # genomes keeping both the motif and the bait pocket, mean over partners (scrims.motif_conservation)
            kd, pg, pf = mo.get("kind") or {}, mo.get("paralogs") or {}, mo.get("profile") or {}
            cv = mo.get("conservation") or {}
            rows.append([i["id"], i["significant"], mo["id"], ";".join(map(str, mo["positions"])),
                         len(mo["carriers"]), kd.get("label", ""), kd.get("description") or "",
                         ";".join(f"{k}:{v}" for k, v in (kd.get("partner_classes") or {}).items()),
                         kd.get("n_partners_with_data", ""), pg.get("n_families", ""),
                         pg.get("n_partners_with_paralog", ""), pg.get("largest_family", ""),
                         pg.get("n_families") == 1 if pg else "",
                         ",".join(mo["linked_by"]), mo["bipartite"],
                         pf.get("score", ""), "" if pf.get("scrambled_mean") is None else pf["scrambled_mean"],
                         "" if pf.get("bar") is None else pf["bar"], pf.get("p", ""), pf.get("clear", ""),
                         (pf.get("consensus") or "") if pf.get("clear") else "",
                         "" if cv.get("co_conservation") is None else cv["co_conservation"],
                         cv.get("n_partners", "") if cv else "", cv.get("n_too_few", "") if cv else "",
                         min((m["elements"][k]["q"] for k in mo["elements"] if m["elements"][k]["q"] is not None), default=""),
                         "antiparallel" if al.get("flipped") else "",
                         ";".join(f"{c['elm']} ({c['tier']}, {c['n_partners_matched']}/{len(mo['carriers'])} partners, p={c['p']:.2g}, "
                                  f"domain {c['domain']})" for c in mo.get("candidates") or []),
                         ";".join(names)])
    tsv("motifs.tsv", ["interface", "interface_significant", "motif", "bait_residues", "n_partners", "kind",
                       "kind_description", "partner_classes", "n_partners_with_data", "n_families",
                       "n_partners_with_paralog", "largest_family", "one_family", "linked_by", "bipartite", "score",
                       "score_random", "score_bar", "p_scrambled", "clear", "consensus",
                       "co_conservation_vertebrates", "n_partners_co_conservation", "n_partners_too_few_orthologs", "element_q_min", "orientation",
                       "known_class", "carriers"], rows)


def write_json(doc, path):
    path.write_text(json.dumps(doc, separators=(",", ":")))
