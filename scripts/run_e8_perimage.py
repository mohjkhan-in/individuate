"""E8 (real): per-image captions make the leakage term I(T;A|Y) non-trivial.

In E2/E1 the caption is built from the pooled context of an identity, hence it is
constant within an identity and the estimated leakage I(T;A|Y) is ~0 for every
source, so the real-data U-vs-AUC correlation only validates I(T;Y). Here each
caption is generated from a SINGLE image (generator input = that image's
embedding), so the caption varies within an identity and can carry that image's
mutable attributes (pose-/look-specific wording). Then:

  * U = I(T;Y) - I(T;A|Y) has a non-zero leakage term (we also report a
    permutation-null floor: the same estimator with attributes shuffled within
    identity, to expose estimator bias);
  * enrolment uses ONE enrolment image's caption per identity, and probes are
    split by how much their attribute profile differs from that enrolment image
    ("same look" = Hamming distance <= median, "changed look" = above it);
  * we test whether the full U predicts changed-look AUC better than I(T;Y)
    alone (the claim of the decomposition).

Sources: attribute / discriminative / rich (if --rich_captions) built per image;
generated (single-image context); generated_pooled (control: identity-pooled
context, caption constant within identity).

Cluster-only (torch + open_clip + data). Example:
  python scripts/run_e8_perimage.py --config configs/vggface2.yaml \\
    --generator_ckpt $HOME/inet_ckpt/vggface2/generator.pt \\
    --rich_captions results/rich_vggface2.json \\
    --max_ids 300 --min_imgs 6 --max_ctx_per_id 10 --seeds 0 1 2 \\
    --out results/e8_perimage_vggface2.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401

import numpy as np

from individuatenet.eval import zero_shot_enrolment
from individuatenet.eval.predict_u import spearman, pearson
from individuatenet.mi import estimate_u
from individuatenet.utils import set_seed


def _permute_within_identity(attr: np.ndarray, ids: np.ndarray, rng) -> np.ndarray:
    """Shuffle attribute rows within each identity (breaks text<->attribute link
    but keeps identity-level attribute statistics): the estimator's null floor."""
    out = attr.copy()
    for i in np.unique(ids):
        rows = np.where(ids == i)[0]
        out[rows] = attr[rng.permutation(rows)]
    return out


def heldout_leak_r2(text, attr, ids, folds=5, ridge=0.1, seed=0):
    """Calibrated, bias-free leakage in [0,1]: held-out R^2 of predicting the
    within-identity-centred attributes from the caption embedding, averaged over
    attributes (negative per-attribute R^2 clipped to 0). Identity-grouped K-fold,
    so there is no in-sample optimism and a shuffled-attribute null is ~0."""
    from individuatenet.mi.np_estimators import _ridge_fit, _ridge_predict

    text = np.asarray(text, dtype=np.float64)
    a = np.asarray(attr, dtype=np.float64).copy()
    ids = np.asarray(ids)
    for i in np.unique(ids):
        m = ids == i
        a[m] -= a[m].mean(axis=0, keepdims=True)
    uniq = np.unique(ids)
    fold_of = dict(zip(uniq, np.random.default_rng(seed).permutation(len(uniq)) % folds))
    f = np.array([fold_of[i] for i in ids])
    sse = np.zeros(a.shape[1])
    sst = np.zeros(a.shape[1])
    for k in range(folds):
        tr, te = f != k, f == k
        if te.sum() == 0 or tr.sum() == 0:
            continue
        w = _ridge_fit(text[tr], a[tr], ridge)
        pred = _ridge_predict(text[te], w)
        sse += ((a[te] - pred) ** 2).sum(axis=0)
        sst += ((a[te] - a[tr].mean(axis=0)) ** 2).sum(axis=0)
    ok = sst > 1e-9
    if not ok.any():
        return 0.0
    return float(np.clip(1.0 - sse[ok] / sst[ok], 0.0, None).mean())


def evaluate_source(row_text, ctx_img_emb, ctx_ids, ctx_attr, probe_emb, probe_ids,
                    probe_attr, id_list, enrol_rows, thr, ks, seed):
    """U-estimate + (all / same-look / changed-look) enrolment for one source.

    row_text:    (n_rows, D) caption embedding of every context image
    enrol_rows:  list over repetitions of int arrays (len(id_list),) -> row index
                 of the enrolment image of each identity
    thr:         per-repetition median look-distance threshold
    """
    est = estimate_u(row_text, ctx_img_emb, ctx_ids, ctx_attr, backend="numpy", seed=seed)
    rng = np.random.default_rng(seed + 12345)
    null = estimate_u(row_text, ctx_img_emb, ctx_ids,
                      _permute_within_identity(ctx_attr, ctx_ids, rng),
                      backend="numpy", seed=seed)
    res = {"u": est.u, "i_ty": est.i_ty, "i_ta_given_y": est.i_ta_given_y,
           "i_ta_null": null.i_ta_given_y,
           "i_ta_debiased": max(est.i_ta_given_y - null.i_ta_given_y, 0.0)}
    res["u_debiased"] = est.i_ty - res["i_ta_debiased"]
    res["leak_r2"] = heldout_leak_r2(row_text, ctx_attr, ctx_ids, seed=seed)
    # both terms in [0, 1]: identity information as a fraction of its ceiling log J,
    # leakage as held-out explained variance of the mutable attributes
    res["u_norm"] = est.i_ty / float(np.log(len(id_list))) - res["leak_r2"]

    id_pos = {i: p for p, i in enumerate(id_list)}
    pid_pos = np.array([id_pos[int(i)] for i in probe_ids])
    acc = {k: [] for k in ("AUC", "EER", "AUC_same", "EER_same", "AUC_changed", "EER_changed")}
    for r, rows in enumerate(enrol_rows):
        gallery = row_text[rows]
        h = np.abs(probe_attr - ctx_attr[rows[pid_pos]]).sum(axis=1)
        for tag, mask in (("", np.ones(len(h), bool)),
                          ("_same", h <= thr[r]), ("_changed", h > thr[r])):
            if mask.sum() < 20:
                continue
            e = zero_shot_enrolment(gallery, id_list, probe_emb[mask], probe_ids[mask],
                                    ks=tuple(ks), seed=seed)
            acc["AUC" + tag].append(e.auc)
            acc["EER" + tag].append(e.eer)
    for k, v in acc.items():
        res[k] = float(np.mean(v)) if v else float("nan")
    res["AUC_drop"] = res["AUC_same"] - res["AUC_changed"]
    return res


def _encode_images(encoders, paths, bs, label):
    chunks = []
    for k in range(0, len(paths), bs):
        chunks.append(encoders.encode_image(paths[k:k + bs]))
        if (k // bs) % 20 == 0:
            print(f"    {label}: {min(k + bs, len(paths))}/{len(paths)}", flush=True)
    return np.concatenate(chunks, axis=0) if chunks else np.zeros((0, encoders.dim))


def run(args) -> dict:
    from individuatenet.utils import load_config
    from individuatenet.data.real import load_dataset
    from individuatenet.data.captions import build_captions, _ATTR_PHRASES, make_rich_lookup
    from individuatenet.models.encoders import FrozenEncoders
    from individuatenet.models.generator import generate_captions, load_generator

    cfg = load_config(args.config)
    dev = cfg.get("device", "cpu")
    ds = list(load_dataset(cfg))
    enc = FrozenEncoders(backbone=cfg.encoders.backbone, pretrained=cfg.encoders.pretrained,
                         device=dev, offline=cfg.encoders.get("offline", False))
    if enc.offline:
        raise SystemExit("encoders loaded OFFLINE (hashing): refusing to run.")
    rich_caps = (json.loads(Path(args.rich_captions).read_text(encoding="utf-8"))
                 if args.rich_captions else None)
    rich_lookup = make_rich_lookup(rich_caps) if rich_caps is not None else None
    gmodel = load_generator(args.generator_ckpt, device=dev)
    max_new = cfg.generator.get("max_new_tokens", 40)

    by_id: dict = {}
    for s in ds:
        by_id.setdefault(s.identity, []).append(s)

    per_seed = []
    examples = {}
    for seed in args.seeds:
        print(f"\n=== seed {seed} ===", flush=True)
        set_seed(seed)
        rng = np.random.default_rng(seed)
        ids = [i for i, v in by_id.items() if len(v) >= args.min_imgs]
        if rich_lookup is not None and not args.no_restrict_to_rich:
            # caption_vlm only captions a subset of identities: evaluate on those
            ids = [i for i in ids if any(rich_lookup(s.image_path) for s in by_id[i])]
            print(f"  restricted to {len(ids)} identities with free-text captions")
        rng.shuffle(ids)
        if args.max_ids:
            ids = ids[: args.max_ids]
        attr_keys = []
        for i in ids:
            cand = [k for k in _ATTR_PHRASES if k in by_id[i][0].attributes]
            if cand:
                attr_keys = cand
                break
        attr_keys = attr_keys or ["Male"]

        ctx_s, probe_s = [], []          # (identity, sample) lists
        for i in ids:
            imgs = list(by_id[i])
            rng.shuffle(imgs)
            n_probe = min(args.max_probe_per_id, max(1, len(imgs) // 2))
            ctx = (imgs[n_probe:] or imgs)[: args.max_ctx_per_id]
            ctx_s += [(i, s) for s in ctx]
            probe_s += [(i, s) for s in imgs[:n_probe]]
        vec = lambda s: np.array([int(s.attributes.get(k, 0)) for k in attr_keys], float)
        ctx_ids = np.array([i for i, _ in ctx_s])
        ctx_attr = np.stack([vec(s) for _, s in ctx_s])
        probe_ids = np.array([i for i, _ in probe_s])
        probe_attr = np.stack([vec(s) for _, s in probe_s])
        print(f"  {len(ids)} identities, {len(ctx_s)} context rows, {len(probe_s)} probes")

        ctx_emb = _encode_images(enc, [s.image_path for _, s in ctx_s], args.img_batch, "context")
        probe_emb = _encode_images(enc, [s.image_path for _, s in probe_s], args.img_batch, "probes")

        # ---- captions per context image ----
        freq = ctx_attr.mean(axis=0)
        caps = {"attribute": [], "discriminative": []}
        rich_hit = 0
        if rich_caps is not None:
            caps["rich"] = []
        for (i, s), a in zip(ctx_s, ctx_attr):
            d = {k: int(v) for k, v in zip(attr_keys, a)}
            caps["attribute"].append(build_captions(d, "attribute"))
            active = sorted([k for k in attr_keys if d[k] == 1],
                            key=lambda k: freq[attr_keys.index(k)])
            caps["discriminative"].append(
                build_captions(d, "discriminative", distinctive_keys=active[: args.distinctive_k]))
            if rich_caps is not None:
                ft = rich_lookup(s.image_path)
                rich_hit += ft is not None
                caps["rich"].append(build_captions(d, "rich", free_text=ft))
        if rich_caps is not None:
            frac = rich_hit / max(len(ctx_s), 1)
            print(f"  rich coverage: {100*frac:.1f}% of context images have a free-text caption")
            if frac < 0.5:
                print("  [warning] low rich coverage: 'rich' is mostly the attribute fallback")
        print("  generating per-image captions ...", flush=True)
        caps["generated"] = generate_captions(gmodel, ctx_emb, device=dev, max_new_tokens=max_new)
        pooled = np.stack([ctx_emb[ctx_ids == i].mean(axis=0) for i in ids])
        pcaps = dict(zip(ids, generate_captions(gmodel, pooled, device=dev, max_new_tokens=max_new)))
        caps["generated_pooled"] = [pcaps[i] for i in ctx_ids]
        # leak-injection control: identical identity information (pooled caption) plus
        # this image's own attribute phrases -> I(T;Y) ~ unchanged, I(T;A|Y) injected.
        caps["pooled+attr"] = [f"{p} {a}" for p, a in zip(caps["generated_pooled"],
                                                          caps["attribute"])]

        # ---- enrolment images and look-distance threshold (shared by all sources) ----
        rows_of = {i: np.where(ctx_ids == i)[0] for i in ids}
        enrol_rows, thr = [], []
        id_pos = {i: p for p, i in enumerate(ids)}
        pid_pos = np.array([id_pos[int(i)] for i in probe_ids])
        for r in range(args.enrol_reps):
            rows = np.array([rows_of[i][r % len(rows_of[i])] for i in ids])
            enrol_rows.append(rows)
            h = np.abs(probe_attr - ctx_attr[rows[pid_pos]]).sum(axis=1)
            thr.append(float(np.median(h)))
        print(f"  look-distance median thresholds per repetition: {thr}")

        seed_res = {}
        embs = {src: enc.encode_text(cl) for src, cl in caps.items()}
        if "rich" in embs and frac < 0.5 and not args.keep_low_rich:
            del embs["rich"]
            print("  dropping 'rich' (coverage < 50%; it would duplicate 'attribute')")
        # embedding-space leakage dose: interpolate attribute-caption and pooled-caption
        # embeddings. w=0 is the clean pooled caption, w=1 the pure attribute caption.
        def _l2(x):
            return x / np.linalg.norm(x, axis=1, keepdims=True)
        for w in (0.25, 0.5, 0.75):
            embs[f"mix_w{int(round(100 * w))}"] = _l2(
                w * embs["attribute"] + (1 - w) * embs["generated_pooled"])
        for src, row_text in embs.items():
            seed_res[src] = evaluate_source(row_text, ctx_emb, ctx_ids, ctx_attr, probe_emb,
                                            probe_ids, probe_attr, ids, enrol_rows, thr,
                                            args.ks, seed)
            m = seed_res[src]
            print(f"  {src:>17}  U={m['u']:+.3f} (i_ty={m['i_ty']:.3f} leak={m['i_ta_given_y']:.3f} "
                  f"null={m['i_ta_null']:.3f} R2={m['leak_r2']:.3f})  AUC all/same/changed="
                  f"{m['AUC']:.3f}/{m['AUC_same']:.3f}/{m['AUC_changed']:.3f}", flush=True)
        per_seed.append(seed_res)
        if not examples:
            for i in ids[:3]:
                examples[str(i)] = {src: [cl[j] for j in rows_of[i][:3]] for src, cl in caps.items()}

    sources = list(per_seed[0])
    keys = ["u", "i_ty", "i_ta_given_y", "i_ta_null", "u_debiased", "leak_r2", "u_norm", "AUC", "EER",
            "AUC_same", "AUC_changed", "EER_same", "EER_changed", "AUC_drop"]
    summary = {s: {k: (float(np.mean([p[s][k] for p in per_seed])),
                       float(np.std([p[s][k] for p in per_seed], ddof=1)) if len(per_seed) > 1 else 0.0)
                   for k in keys} for s in sources}

    pts = [(s, p[s]) for p in per_seed for s in sources]
    col = lambda k: [m[k] for _, m in pts]
    corr = {
        "n_points": len(pts),
        "spearman_U_vs_AUCchanged": spearman(col("u"), col("AUC_changed")),
        "spearman_Udebiased_vs_AUCchanged": spearman(col("u_debiased"), col("AUC_changed")),
        "spearman_Ity_vs_AUCchanged": spearman(col("i_ty"), col("AUC_changed")),
        "pearson_U_vs_AUCchanged": pearson(col("u"), col("AUC_changed")),
        "pearson_Ity_vs_AUCchanged": pearson(col("i_ty"), col("AUC_changed")),
        "spearman_leak_vs_AUCdrop": spearman(col("i_ta_given_y"), col("AUC_drop")),
        "spearman_leakR2_vs_AUCdrop": spearman(col("leak_r2"), col("AUC_drop")),
        "spearman_leakR2_vs_AUCchanged": spearman(col("leak_r2"), col("AUC_changed")),
        "spearman_Unorm_vs_AUCchanged": spearman(col("u_norm"), col("AUC_changed")),
        "pearson_Unorm_vs_AUCchanged": pearson(col("u_norm"), col("AUC_changed")),
    }
    # does the leakage add anything once I(T;Y) is accounted for? correlate leak_r2 with
    # the residual of changed-look AUC after a linear fit on I(T;Y)
    x, y = np.asarray(col("i_ty")), np.asarray(col("AUC_changed"))
    resid = y - np.polyval(np.polyfit(x, y, 1), x)
    corr["partial_spearman_leakR2_vs_AUCchanged_given_Ity"] = spearman(col("leak_r2"), list(resid))
    corr["partial_pearson_leakR2_vs_AUCchanged_given_Ity"] = pearson(col("leak_r2"), list(resid))
    print("\n| source | U | I(T;Y) | I(T;A|Y) | null | R2 leak | U_norm | AUC all | AUC same | AUC changed |"
          "\n|---|---|---|---|---|---|---|---|---|---|")
    for s, m in summary.items():
        print(f"| {s} | {m['u'][0]:+.3f} | {m['i_ty'][0]:.3f} | {m['i_ta_given_y'][0]:.3f} | "
              f"{m['i_ta_null'][0]:.3f} | {m['leak_r2'][0]:.3f} | {m['u_norm'][0]:+.3f} | "
              f"{m['AUC'][0]:.3f} | {m['AUC_same'][0]:.3f} | {m['AUC_changed'][0]:.3f} |")
    print("\ncorrelations over (source, seed) points:")
    for k, v in corr.items():
        print(f"  {k}: {v:+.3f}" if isinstance(v, float) else f"  {k}: {v}")
    return {"dataset": cfg.data.name, "seeds": list(args.seeds), "summary": summary,
            "corr": corr, "per_seed": per_seed, "examples": examples}


def main() -> None:
    ap = argparse.ArgumentParser(description="E8: per-image captions / full-U test.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--generator_ckpt", required=True)
    ap.add_argument("--rich_captions", default=None)
    ap.add_argument("--no_restrict_to_rich", action="store_true",
                    help="do not restrict identities to those with free-text captions")
    ap.add_argument("--keep_low_rich", action="store_true",
                    help="keep the 'rich' source even when its coverage is < 50%")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--min_imgs", type=int, default=6)
    ap.add_argument("--max_ids", type=int, default=300)
    ap.add_argument("--max_ctx_per_id", type=int, default=10)
    ap.add_argument("--max_probe_per_id", type=int, default=4)
    ap.add_argument("--enrol_reps", type=int, default=3,
                    help="enrolment image draws per identity (averaged)")
    ap.add_argument("--distinctive_k", type=int, default=3)
    ap.add_argument("--ks", type=int, nargs="+", default=[1, 5, 10])
    ap.add_argument("--img_batch", type=int, default=64)
    ap.add_argument("--out", default="results/e8_perimage.json")
    args = ap.parse_args()

    print(f"\nE8 (real) -- per-image captions ({args.config})\n")
    payload = run(args)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nsaved -> {out}")


if __name__ == "__main__":
    main()
