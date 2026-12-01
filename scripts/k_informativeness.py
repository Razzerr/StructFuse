"""How much does each additional retrieved template add? Model-free, by K.

For every evaluated chain the production `PriorBuilder.build_one` is called with
`topk = K` for K = 1..kmax, and the projected template inputs are compared with
the evaluation labels. No model is trained or run. Four quantities per K, over
valid unique long-range pairs (i < j, |i-j| >= 24, both residues resolved), in
the evaluated window:

    cov   share of true contacts with a non-zero template count (N > 0), i.e.
          supported by at least one of the K templates
    fp    share of non-contacts with N > 0
    pl    expected P@L_long of the contact prior P alone, pairs ranked by P with
          uniformly random tie-breaking; budget min(window length, valid pairs),
          as in the evaluation metric
    inf   share of pairs with any distance information (histogram not entirely
          in the "no assignment" channel), contact or not

The marginal contribution of template K is the difference K - (K-1).

Why this is the production computation and not a re-implementation:
  - every prior, count and histogram comes from `build_one` itself;
  - the only change is that one FAISS search per chain (kmax + margin hits) is
    reused for the smaller K. `select_templates` keeps hits in retrieval order,
    so the K templates are the first K of the kmax ranking;
  - GATE: at the production K (data.topk, 4) the result must be bit-identical to
    the prior, count and histogram built by the evaluation collate for the same
    chain in the same run. Any mismatch is recorded and fails the run.
Labels, masks and windows come from that evaluation collate (centre crop).

Aggregation: per chain, mean within cluster, unweighted mean over clusters, as
every headline metric; differences against the production K carry a 95%
cluster-bootstrap interval (paired_significance._bootstrap_ci, seed 0).

This measures the information in the templates, not how a trained model uses
it, and it says nothing about a model trained at another K.

Outputs (Hydra run dir): k_info_per_chain.tsv, k_info_summary.tsv,
k_info_contrasts.tsv, k_info_manifest.json.

SUBMIT AS A JOB (the 650M index needs ~12 GiB before the first batch):
    ./configs/experiment/launch_preflight.sh --only k-info-2026cb
"""

from __future__ import annotations

import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

import rootutils

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)
sys.path.insert(0, str(Path(__file__).resolve().parent))

LONG_RANGE_MIN_SEP = 24
METRICS = ("cov", "fp", "pl", "inf")
UNKNOWN_EPS = 1e-6
BOOTSTRAP_RESAMPLES = 10_000


# ── pure helpers ────────────────────────────────────────────────────────────

def expected_precision_at(scores: np.ndarray, labels: np.ndarray, m: int) -> float:
    """Expected precision of the top `m` when ties are broken uniformly at random.

    A tie group straddling the cut contributes its positives in proportion to the
    slots it gets. Deterministic, and it does not reward an arbitrary order among
    equal scores (the prior has many exact ties, zeros above all).
    """
    if m <= 0 or scores.size == 0:
        return float("nan")
    m = min(int(m), scores.size)
    order = np.argsort(-scores, kind="stable")
    s = scores[order]
    y = labels[order].astype(np.float64)
    starts = np.flatnonzero(np.r_[True, s[1:] != s[:-1]])
    ends = np.r_[starts[1:], s.size]
    tp = 0.0
    taken = 0
    for a, b in zip(starts, ends):
        n = b - a
        pos = float(y[a:b].sum())
        if taken + n <= m:
            tp += pos
            taken += n
            if taken == m:
                break
        else:
            tp += pos * (m - taken) / n
            taken = m
            break
    return tp / m


def long_range_pairs(pair_mask: np.ndarray) -> np.ndarray:
    """Valid unique long-range pairs: both residues resolved, j - i >= 24."""
    L = pair_mask.shape[0]
    i, j = np.indices((L, L))
    return (pair_mask > 0) & (j - i >= LONG_RANGE_MIN_SEP)


def chain_metrics(out: Dict, contact: np.ndarray, valid: np.ndarray, seq_len: int) -> Dict[str, float]:
    """The four quantities for one chain and one K, from a `build_one` output."""
    y = contact[valid] > 0.5
    n_valid = int(valid.sum())
    n_pos = int(y.sum())
    nan = float("nan")
    if n_valid == 0:
        return {"cov": nan, "fp": nan, "pl": nan, "inf": nan}
    supported = out["count"][valid] > 0
    informed = out["dist_bins"][0][valid] < 1.0 - UNKNOWN_EPS
    return {
        "cov": float((supported & y).sum()) / n_pos if n_pos else nan,
        "fp": float((supported & ~y).sum()) / (n_valid - n_pos) if n_valid > n_pos else nan,
        "pl": expected_precision_at(out["prior"][valid], y, min(int(seq_len), n_valid)),
        "inf": float(informed.mean()),
    }


class CachedFetch:
    """One FAISS search per chain, reused for every K.

    `topk_precomputed(pid, n)` returns the first n admissible hits in score order,
    so a smaller request is a prefix of a larger one; a request beyond the cached
    size (more refusals than the margin) goes to the index, exactly as in
    production. Everything else is delegated.
    """

    def __init__(self, inner, n_cached: int):
        self._inner = inner
        self._n = int(n_cached)
        self._hits: Dict[tuple, list] = {}
        self.calls_through = 0

    def topk_precomputed(self, pid, n, **kw):
        key = (pid, tuple(sorted(kw.items())))
        if key not in self._hits:
            self._hits[key] = list(self._inner.topk_precomputed(pid, self._n, **kw))
            self.calls_through += 1
        if n <= self._n:
            return self._hits[key][:n]
        self.calls_through += 1
        return self._inner.topk_precomputed(pid, n, **kw)

    def __getattr__(self, name):
        return getattr(self._inner, name)


def analyse_chain(builder, pid: str, seq: str, crop_start: int, crop_end: int,
                  contact: np.ndarray, pair_mask: np.ndarray, kmax: int,
                  production: Optional[Dict[str, np.ndarray]] = None,
                  production_k: Optional[int] = None) -> Dict:
    """Metrics for K = 1..kmax via the production builder, plus the gate.

    `production` holds the evaluation collate's prior/count/dist_bins and
    n_templates for this chain; at K = production_k the builder output must be
    bit-identical to it. The builder is restored afterwards.
    """
    from src.data.utils.template_selection import CANDIDATE_MARGIN

    valid = long_range_pairs(pair_mask)
    seq_len = crop_end - crop_start
    y = contact[valid] > 0.5
    row: Dict = {
        "seq_len": int(seq_len),
        "n_valid_long": int(valid.sum()),
        "n_pos_long": int(y.sum()),
    }
    saved_topk, saved_index = builder.topk, builder.faiss_index
    builder.faiss_index = CachedFetch(saved_index, kmax + CANDIDATE_MARGIN)
    gate = {"checked": production is not None and production_k is not None and production_k <= kmax}
    try:
        for k in range(1, kmax + 1):
            builder.topk = k
            out = builder.build_one(pid, seq, crop_start, crop_end, filter_holdout=False)
            for name, v in chain_metrics(out, contact, valid, seq_len).items():
                row[f"{name}_{k}"] = v
            row[f"n_tpl_{k}"] = int(out["n_templates_retrieved"])
            if gate["checked"] and k == production_k:
                gate["prior"] = bool(np.array_equal(out["prior"], production["prior"]))
                gate["count"] = bool(np.array_equal(out["count"], production["count"]))
                gate["dist"] = bool(np.array_equal(out["dist_bins"], production["dist_bins"]))
                gate["n_tpl"] = int(out["n_templates_retrieved"]) == int(production["n_templates"])
        row["faiss_calls"] = builder.faiss_index.calls_through
    finally:
        builder.topk, builder.faiss_index = saved_topk, saved_index
    row["gate_checked"] = int(gate["checked"])
    row["gate_ok"] = int(all(gate.get(k, False) for k in ("prior", "count", "dist", "n_tpl"))) \
        if gate["checked"] else -1
    return row


def make_collate(datamodule, kmax: int, split: str):
    """The evaluation collate, followed by the K analysis in the same worker."""
    base = datamodule._collate_eval
    builder = datamodule._prior_builder
    production_k = int(builder.topk)

    def collate(batch):
        out = base(batch)
        rows = []
        for b in range(len(out["pid"])):
            cs, ce = (int(x) for x in out["crop_bounds"][b])
            L = ce - cs
            production = {
                "prior": out["prior"][b, 0, :L, :L].numpy(),
                "count": out["count"][b, 0, :L, :L].numpy(),
                "dist_bins": out["tpl_dist_bins"][b, :, :L, :L].numpy(),
                "n_templates": int(out["n_templates_retrieved"][b]),
            }
            row = {
                "split": split,
                "sample_id": out["pid"][b],
                "subset": out["subset"][b],
                "cluster_id": int(out["cluster_id"][b]),
            }
            row.update(analyse_chain(
                builder, out["pid"][b], out["seq"][b], cs, ce,
                out["contact"][b, :L, :L].numpy(), out["pair_mask"][b, :L, :L].numpy(),
                kmax, production, production_k))
            rows.append(row)
        return {"rows": rows}

    return collate


# ── aggregation ─────────────────────────────────────────────────────────────

def cluster_mean(rows: List[Dict], field: str) -> tuple:
    """(cluster-balanced mean, chain mean, n chains, n clusters); NaN rows skipped,
    unknown clusters dropped rather than pooled."""
    per = defaultdict(list)
    chain = []
    for r in rows:
        v = r[field]
        if v != v:
            continue
        chain.append(v)
        if r["cluster_id"] >= 0:
            per[r["cluster_id"]].append(v)
    if not per:
        return float("nan"), float("nan"), 0, 0
    cb = sum(sum(v) / len(v) for v in per.values()) / len(per)
    return cb, sum(chain) / len(chain), len(chain), len(per)


def summarize(rows: List[Dict], kmax: int, production_k: int) -> tuple:
    from paired_significance import _bootstrap_ci, _cluster_means

    by_group: Dict[tuple, List[Dict]] = defaultdict(list)
    for r in rows:
        by_group[(r["split"], "ALL")].append(r)
        if r["subset"] == "casp16":
            by_group[(r["split"], "casp16")].append(r)
    summary, contrasts = [], []
    for (split, subset), grp in sorted(by_group.items()):
        for k in range(1, kmax + 1):
            rec = {"split": split, "subset": subset, "K": k}
            for m in METRICS:
                cb, ch, n, g = cluster_mean(grp, f"{m}_{k}")
                rec.update({m: cb, f"{m}_chain": ch, f"n_{m}": n, f"clusters_{m}": g})
            summary.append(rec)
        for m in METRICS:
            base = np.array([r[f"{m}_{production_k}"] for r in grp], dtype=float)
            cl = np.array([r["cluster_id"] for r in grp])
            for k in range(1, kmax + 1):
                if k == production_k:
                    continue
                cur = np.array([r[f"{m}_{k}"] for r in grp], dtype=float)
                keep = np.isfinite(base) & np.isfinite(cur) & (cl >= 0)
                if keep.sum() < 2:
                    continue
                delta = cur[keep] - base[keep]
                units = _cluster_means(delta, cl[keep])
                lo, hi = _bootstrap_ci(delta, BOOTSTRAP_RESAMPLES, clusters=cl[keep], seed=0)
                contrasts.append({
                    "split": split, "subset": subset, "metric": m, "K": k,
                    "versus_K": production_k, "delta": float(units.mean()),
                    "ci95_lo": lo, "ci95_hi": hi,
                    "n_chains": int(keep.sum()), "n_clusters": int(units.size),
                })
    return summary, contrasts


def write_tsv(path: Path, rows: List[Dict]) -> None:
    fields = list(rows[0].keys())
    with open(path, "w") as f:
        f.write("\t".join(fields) + "\n")
        for r in rows:
            f.write("\t".join(repr(r[k]) if isinstance(r[k], float) else str(r[k])
                              for k in fields) + "\n")
    print(f"Wrote {path} ({len(rows)} rows)", flush=True)


# ── entry point ─────────────────────────────────────────────────────────────

def _main(cfg) -> None:
    import hydra
    import torch
    from torch.utils.data import DataLoader

    torch.manual_seed(int(cfg.get("seed", 42)))
    opts = cfg.get("kinfo", {}) or {}
    kmax = int(opts.get("kmax", 16))
    max_chains = opts.get("max_chains", None)  # smoke runs only; implies a partial scan
    max_chains = None if max_chains in (None, "all") else int(max_chains)

    datamodule = hydra.utils.instantiate(cfg.data)
    datamodule.setup(stage="validate")
    datamodule.setup(stage="test")
    builder = datamodule._prior_builder
    if builder is None:
        raise RuntimeError("no PriorBuilder: data.topk must be the production K, not 0")
    production_k = int(builder.topk)
    if not builder.compute_dist_bins:
        raise RuntimeError("data.compute_dist_bins must be true (the histograms are measured)")
    if production_k > kmax:
        raise RuntimeError(f"kmax={kmax} is below the production K={production_k}")
    workers = int(cfg.data.get("num_workers", 0))
    print(f"kmax={kmax} production K={production_k} workers={workers} "
          f"index={cfg.data.get('index_dir')} cap={cfg.data.get('max_chains_per_cluster')}",
          flush=True)

    rows: List[Dict] = []
    populations = {}
    for split, ds in (("val", datamodule.dset_val), ("test", datamodule.dset_test)):
        loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=workers,
                            collate_fn=make_collate(datamodule, kmax, split),
                            pin_memory=False, persistent_workers=False)
        split_rows = []
        for i, batch in enumerate(loader):
            split_rows.extend(batch["rows"])
            if (i + 1) % 2000 == 0:
                print(f"  {split}: {i + 1} chains", flush=True)
            if max_chains is not None and len(split_rows) >= max_chains:
                break
        ids = {r["sample_id"] for r in split_rows}
        if len(ids) != len(split_rows):
            raise RuntimeError(f"{split}: duplicate sample ids")
        populations[split] = {"dataset": len(ds), "scanned": len(split_rows)}
        if max_chains is None and len(split_rows) != len(ds):
            raise RuntimeError(f"{split}: scanned {len(split_rows)} of {len(ds)} chains")
        rows.extend(split_rows)
        print(f"  {split}: {len(split_rows)} chains", flush=True)

    checked = [r for r in rows if r["gate_checked"]]
    failed = [r["sample_id"] for r in checked if r["gate_ok"] != 1]
    summary, contrasts = summarize(rows, kmax, production_k)

    from hydra.core.hydra_config import HydraConfig
    out_dir = Path(HydraConfig.get().runtime.output_dir)
    write_tsv(out_dir / "k_info_per_chain.tsv", rows)
    write_tsv(out_dir / "k_info_summary.tsv", summary)
    write_tsv(out_dir / "k_info_contrasts.tsv", contrasts)
    manifest = {
        "kmax": kmax, "production_k": production_k,
        "index_dir": str(cfg.data.get("index_dir")),
        "experiment_backbone": str(cfg.model.get("esm_model")),
        "cap": cfg.data.get("max_chains_per_cluster"),
        "alignment": cfg.data.get("alignment"), "template_weighting": cfg.data.get("template_weighting"),
        "populations": populations, "partial": max_chains is not None,
        "gate": {"chains_checked": len(checked), "failed": len(failed), "failed_ids": failed[:50]},
        "git_commit": os.environ.get("STRUCTFUSE_GIT_COMMIT", ""),
        "bootstrap": {"unit": "cluster", "resamples": BOOTSTRAP_RESAMPLES, "seed": 0},
    }
    (out_dir / "k_info_manifest.json").write_text(json.dumps(manifest, indent=2))

    print(f"\nGATE: {len(checked) - len(failed)}/{len(checked)} chains bit-identical to the "
          f"production prior/count/histogram at K={production_k}", flush=True)
    fmt = lambda v: "nan" if v != v else f"{100 * v:6.2f}"  # noqa: E731
    for r in summary:
        if r["subset"] == "ALL" and r["K"] in (1, 2, 4, 8, 16):
            print(f"  [{r['split']}] K={r['K']:>2}  cov {fmt(r['cov'])}  fp {fmt(r['fp'])}  "
                  f"P@L(prior) {fmt(r['pl'])}  informed {fmt(r['inf'])}", flush=True)
    if failed:
        raise RuntimeError(f"gate failed for {len(failed)} chains (first: {failed[:5]})")


def main():
    import hydra

    @hydra.main(version_base="1.3", config_path="../configs", config_name="train.yaml")
    def _entry(cfg) -> None:
        _main(cfg)

    _entry()


if __name__ == "__main__":
    main()
