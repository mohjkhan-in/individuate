"""Offline check of scripts/run_e8_perimage.py:evaluate_source (numpy only)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np

from run_e8_perimage import evaluate_source, _permute_within_identity


def _l2(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def test_perimage_leak_and_changed_look():
    rng = np.random.default_rng(0)
    n_id, n_ctx, n_probe, d, k = 80, 8, 4, 32, 6
    z = rng.normal(size=(n_id, d))
    w = rng.normal(size=(k, d)) * 1.5

    def make(n_per):
        ids = np.repeat(np.arange(n_id), n_per)
        a = (rng.random((len(ids), k)) < 0.5).astype(float)
        img = _l2(z[ids] + a @ w + 0.3 * rng.normal(size=(len(ids), d)))
        return ids, a, img

    ctx_ids, ctx_attr, ctx_emb = make(n_ctx)
    p_ids, p_attr, p_emb = make(n_probe)
    id_list = list(range(n_id))
    rows_of = {i: np.where(ctx_ids == i)[0] for i in id_list}
    enrol_rows, thr = [], []
    pos = np.array(p_ids)
    for r in range(3):
        rows = np.array([rows_of[i][r] for i in id_list])
        enrol_rows.append(rows)
        thr.append(float(np.median(np.abs(p_attr - ctx_attr[rows[pos]]).sum(1))))

    texts = {
        "const": _l2(z[ctx_ids]),                                          # identity only
        "indiv": _l2(z[ctx_ids] + 0.2 * rng.normal(size=(len(ctx_ids), d))),
        "attr": _l2(ctx_attr @ w + 0.2 * rng.normal(size=(len(ctx_ids), d))),
    }
    res = {s: evaluate_source(t, ctx_emb, ctx_ids, ctx_attr, p_emb, p_ids, p_attr,
                              id_list, enrol_rows, thr, (1, 5), 0) for s, t in texts.items()}
    for s, m in res.items():
        print(s, {k_: round(v, 3) for k_, v in m.items()})
    # attribute-carrying captions leak far more than identity-only ones
    assert res["attr"]["i_ta_given_y"] > res["indiv"]["i_ta_given_y"] + 0.3
    # and lose more AUC when the look changes
    assert res["attr"]["AUC_drop"] > res["indiv"]["AUC_drop"]
    assert res["indiv"]["u"] > res["attr"]["u"]


def test_permute_within_identity_preserves_per_identity_multiset():
    ids = np.repeat(np.arange(5), 6)
    a = np.random.default_rng(1).integers(0, 2, size=(30, 4)).astype(float)
    p = _permute_within_identity(a, ids, np.random.default_rng(2))
    for i in range(5):
        m = ids == i
        assert np.allclose(np.sort(a[m], axis=0), np.sort(p[m], axis=0))


def test_rich_lookup_full_path_keys():
    from individuatenet.data.captions import make_rich_lookup
    rich = {"/a/vgg/train/n000001/0001_01.jpg": "A", "/a/vgg/train/n000002/0001_01.jpg": "B",
            "/a/celeba/img_align_celeba/000001.jpg": "C"}
    lk = make_rich_lookup(rich)
    assert lk("/a/vgg/train/n000001/0001_01.jpg") == "A"          # exact
    assert lk("/other/root/n000002/0001_01.jpg") == "B"           # parent/name
    assert lk("/x/y/000001.jpg") == "C"                           # unique basename
    assert lk("/x/n000009/0001_01.jpg") is None                   # ambiguous basename
    assert lk("C:\\d\\n000001\\0001_01.jpg") == "A"               # windows separators


def test_heldout_leak_r2():
    from run_e8_perimage import heldout_leak_r2
    rng = np.random.default_rng(3)
    n_id, n, d, k = 60, 8, 32, 5
    ids = np.repeat(np.arange(n_id), n)
    z = rng.normal(size=(n_id, d))
    a = (rng.random((len(ids), k)) < 0.5).astype(float)
    w = rng.normal(size=(k, d))
    ident = _l2(z[ids])
    leaky = _l2(z[ids] + 2.0 * a @ w)
    assert heldout_leak_r2(ident, a, ids) < 0.05          # constant per identity -> ~0
    assert heldout_leak_r2(leaky, a, ids) > 0.5           # attribute info recoverable
    shuf = _permute_within_identity(a, ids, rng)
    assert heldout_leak_r2(leaky, shuf, ids) < 0.1        # null ~ 0 (no in-sample bias)


if __name__ == "__main__":
    test_heldout_leak_r2()
    test_rich_lookup_full_path_keys()
    test_perimage_leak_and_changed_look()
    test_permute_within_identity_preserves_per_identity_multiset()
    print("OK")
