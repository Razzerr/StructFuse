"""scripts/k_informativeness.py: model-free information per retrieved template.

Drives the real `PriorBuilder.build_one` on template NPZs written to disk; only the
FAISS lookup and the parasail alignment are replaced. Pins: expected P@L under
random tie-breaking, one FAISS search reused as a prefix for every K, the result
at the production K bit-identical to a plain `build_one` (the gate), the gate
catching a difference, the builder left as it was found, and the cumulative
quantities matching a hand count.

Plain-python: `python tests/phase0/test_k_informativeness.py`.
"""

import sys
import tempfile
import types
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
try:
    import parasail  # noqa: F401
except ModuleNotFoundError:
    stub_p = types.ModuleType("parasail")
    stub_p.matrix_create = lambda *a, **k: None
    sys.modules["parasail"] = stub_p
try:
    import blosum  # noqa: F401
except ModuleNotFoundError:
    stub = types.ModuleType("blosum")
    stub.BLOSUM = lambda *a, **k: defaultdict(lambda: defaultdict(int))
    sys.modules["blosum"] = stub
try:
    import rootutils  # noqa: F401
except ModuleNotFoundError:
    stub_r = types.ModuleType("rootutils")
    stub_r.setup_root = lambda *a, **k: None
    sys.modules["rootutils"] = stub_r

from src.data.components.dataset import PriorBuilder  # noqa: E402
from src.data.utils import align  # noqa: E402
from src.data.utils.template_selection import SAME_PROTEIN_COVERAGE, SAME_PROTEIN_IDENTITY  # noqa: E402
import k_informativeness as ki  # noqa: E402

L = 30
# Query truth: three long-range contacts (|i-j| >= 24).
TRUE = [(2, 28), (5, 29), (0, 25)]
# Template contacts; t1 and t2 share (2, 28), t3 adds (0, 25), every template adds a false one.
TPL = {
    "1abc_A": [(2, 28), (3, 27)],
    "2xyz_A": [(2, 28), (5, 29), (1, 26)],
    "3def_A": [(0, 25), (4, 29)],
}


def _contact(pairs):
    c = np.zeros((L, L), np.uint8)
    for i, j in pairs:
        c[i, j] = c[j, i] = 1
    return c


def _write(d: Path, stem: str) -> Path:
    coords = np.zeros((L, 3), np.float32)
    coords[:, 0] = np.arange(L) * 3.8
    path = d / f"{stem}.npz"
    np.savez_compressed(path, seq=np.array("C" * L, dtype=object), coords=coords,
                        coords_cb=coords, cb_source=np.ones(L, np.uint8), contact_atom="CB",
                        contact=_contact(TPL[stem]), mask=np.ones(L, np.uint8), L=np.int32(L))
    return path


class _Index:
    """Ranked admissible hits; counts the searches it serves."""

    def __init__(self, ranking):
        self.ranking = ranking
        self.calls = []

    def topk_precomputed(self, pid, n, **kw):
        self.calls.append(n)
        return self.ranking[:n]


def _builder(tmp: Path, topk: int) -> PriorBuilder:
    paths = {s: _write(tmp, s) for s in TPL}
    b = PriorBuilder.__new__(PriorBuilder)
    b.faiss_index = _Index([("1abc_A", 0.99), ("2xyz_A", 0.98), ("3def_A", 0.97)])
    b.topk, b.use_blosum, b.only_positive_transfer = topk, True, False
    b.min_seq_sep, b.min_template_similarity, b.random_retrieval = 6, 0.0, False
    b.compute_dist_bins, b._needs_coords, b._tpl_atom = True, True, None
    b.alignment, b.template_weighting = "local", "alignment"
    b.same_protein_identity, b.same_protein_coverage = SAME_PROTEIN_IDENTITY, SAME_PROTEIN_COVERAGE
    b._id_to_npz, b._tpl_cache, b._max_tpl_cache = paths, {}, 100
    return b


class _Aligned:
    """Identity alignment (residue i -> i) in place of parasail."""

    def __enter__(self):
        self.saved = align.local_alignment
        align.local_alignment = lambda *a, **k: ("", "", np.arange(L), np.arange(L))

    def __exit__(self, *exc):
        align.local_alignment = self.saved


def _pair_mask():
    m = np.ones((L, L), np.float32)
    np.fill_diagonal(m, 0)
    return m


def _production(b, k):
    saved = b.topk
    b.topk = k
    try:
        out = b.build_one("q_A", "A" * L, 0, L, filter_holdout=False)
    finally:
        b.topk = saved
    return {"prior": out["prior"], "count": out["count"], "dist_bins": out["dist_bins"],
            "n_templates": out["n_templates_retrieved"]}


def test_expected_precision_breaks_ties_at_random():
    p = ki.expected_precision_at
    assert p(np.array([3., 2., 1., 0.]), np.array([1, 0, 1, 0]), 2) == 0.5
    # three tied at the top, two of them positive, two slots: 2 * 2/3 expected hits
    assert abs(p(np.array([1., 1., 1., 0.]), np.array([1, 1, 0, 0]), 2) - (4 / 3) / 2) < 1e-12
    # all zero: random choice among four, one positive
    assert abs(p(np.zeros(4), np.array([1, 0, 0, 0]), 2) - 0.25) < 1e-12
    assert p(np.array([1., 0.]), np.array([1, 0]), 5) == 0.5  # budget clipped to the pairs available
    assert np.isnan(p(np.zeros(0), np.zeros(0), 3))


def test_cached_fetch_serves_prefixes_from_one_search():
    inner = _Index([(f"t{i}", 1 - i / 100) for i in range(40)])
    cf = ki.CachedFetch(inner, 32)
    assert cf.topk_precomputed("q", 5) == inner.ranking[:5]
    assert cf.topk_precomputed("q", 20) == inner.ranking[:20]
    assert inner.calls == [32], inner.calls
    assert cf.topk_precomputed("q", 36) == inner.ranking[:36]  # beyond the cache: the index again
    assert inner.calls == [32, 36] and cf.calls_through == 2
    assert cf.ranking is inner.ranking  # other attributes are delegated


def test_production_k_reproduces_build_one_and_the_builder_is_restored():
    with tempfile.TemporaryDirectory() as tmp, _Aligned():
        b = _builder(Path(tmp), topk=2)
        index = b.faiss_index
        production = _production(b, 2)
        row = ki.analyse_chain(b, "q_A", "A" * L, 0, L, _contact(TRUE), _pair_mask(),
                               kmax=3, production=production, production_k=2)
        assert row["gate_checked"] == 1 and row["gate_ok"] == 1, row
        assert b.topk == 2 and b.faiss_index is index, "builder must be left as found"
        assert row["faiss_calls"] == 1, row["faiss_calls"]


def test_gate_catches_a_different_prior():
    with tempfile.TemporaryDirectory() as tmp, _Aligned():
        b = _builder(Path(tmp), topk=2)
        production = _production(b, 2)
        production["prior"] = production["prior"].copy()
        production["prior"][2, 28] += 1e-7
        row = ki.analyse_chain(b, "q_A", "A" * L, 0, L, _contact(TRUE), _pair_mask(),
                               kmax=3, production=production, production_k=2)
        assert row["gate_ok"] == 0, row


def test_cumulative_quantities_match_a_hand_count():
    """Long-range valid pairs: j - i >= 24 over 30 residues -> 21 pairs; 3 true."""
    with tempfile.TemporaryDirectory() as tmp, _Aligned():
        b = _builder(Path(tmp), topk=2)
        row = ki.analyse_chain(b, "q_A", "A" * L, 0, L, _contact(TRUE), _pair_mask(), kmax=3)
        assert row["n_valid_long"] == 21 and row["n_pos_long"] == 3, row
        # t1 supports (2,28); t2 adds (5,29); t3 adds (0,25)
        assert abs(row["cov_1"] - 1 / 3) < 1e-12 and abs(row["cov_2"] - 2 / 3) < 1e-12
        assert abs(row["cov_3"] - 1.0) < 1e-12
        # false supported: t1 (3,27); t2 (1,26); t3 (4,29) -> 1, 2, 3 of 18 non-contacts
        assert [round(row[f"fp_{k}"] * 18) for k in (1, 2, 3)] == [1, 2, 3], row
        # every pair is aligned with every template, so all have distance information
        assert row["inf_1"] == row["inf_3"] == 1.0
        assert [row[f"n_tpl_{k}"] for k in (1, 2, 3)] == [1, 2, 3]
        assert row["gate_checked"] == 0 and row["gate_ok"] == -1


def test_real_evaluation_collate_feeds_the_gate():
    """The wrapper reads labels, masks, window and the production prior from the
    real `collate_padded`; at the production K the gate must pass end to end."""
    from functools import partial
    from src.data.components.dataset import collate_padded

    with tempfile.TemporaryDirectory() as tmp, _Aligned():
        b = _builder(Path(tmp), topk=2)
        mask = np.ones(L, np.uint8)
        mask[26] = 0  # unresolved: its long-range pairs (0,26), (1,26), (2,26) leave the valid set
        item = {"pid": "q_A", "seq": "A" * L, "L": L, "contact": _contact(TRUE), "mask": mask,
                "coords": None, "subset": "casp16", "cluster_id": 11}
        dm = types.SimpleNamespace(
            _prior_builder=b,
            _collate_eval=partial(collate_padded, crop_size=384, crop_mode="center", min_seq_sep=6,
                                  include_diagonal=False, seed=42, prior_builder=b, filter_holdout=False))
        out = ki.make_collate(dm, kmax=3, split="test")([item])
        (row,) = out["rows"]
        assert row["gate_checked"] == 1 and row["gate_ok"] == 1, row
        assert (row["sample_id"], row["subset"], row["cluster_id"], row["split"]) == ("q_A", "casp16", 11, "test")
        assert row["n_valid_long"] == 21 - 3 and row["n_pos_long"] == 3, row


def test_cluster_mean_drops_nan_and_unknown_clusters():
    rows = [{"cluster_id": 1, "x": 1.0}, {"cluster_id": 1, "x": 0.0}, {"cluster_id": 2, "x": 1.0},
            {"cluster_id": 2, "x": float("nan")}, {"cluster_id": -1, "x": 0.0}]
    cb, chain, n, g = ki.cluster_mean(rows, "x")
    assert abs(cb - 0.75) < 1e-12 and abs(chain - 0.5) < 1e-12 and n == 4 and g == 2, (cb, chain, n, g)


def _run_all():
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"PASS {fn.__name__}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"FAIL {fn.__name__}: {type(exc).__name__}: {exc}")
    print(f"\n{len(fns) - failed}/{len(fns)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(_run_all())
