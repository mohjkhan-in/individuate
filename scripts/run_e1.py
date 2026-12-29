"""E1: zero-shot enrolment main table.

For each caption source (attribute / discriminative / rich / generated) we
enrol every unseen identity from a single caption embedding and match held-out
probe images against that text gallery. Reports EER / AUC / Rank-1 (mean +/- std
over seeds) and writes a markdown + JSON table.

Offline (`--synthetic`, default): numpy only, no encoders, no data. The caption
sources map to synthetic individuation levels, so you should see EER fall and
AUC rise from `attribute` to `generated` -- the shape of Table 1.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401

import numpy as np

from individuatenet.data.synthetic import SOURCE_INDIVIDUATION, make_regime, split_context_probe
from individuatenet.eval import zero_shot_enrolment
from individuatenet.utils import set_seed


def _agg(values):
    arr = np.asarray(values, dtype=np.float64)
    return float(arr.mean()), float(arr.std())


def run_synthetic(args) -> dict:
    sources = list(SOURCE_INDIVIDUATION.keys())
    results = {s: {"EER": [], "AUC": [], "Rank-1": []} for s in sources}

    for seed in range(args.seeds):
        set_seed(seed)
        reg = make_regime(
            n_ids=args.n_ids, imgs_per_id=args.imgs_per_id,
            dim=args.dim, attr_dim=args.attr_dim, seed=seed,
        )
        _, probe_idx = split_context_probe(reg, test_frac=args.test_frac, seed=seed)
        probe_emb = reg.image_emb[probe_idx]
        probe_ids = reg.id_labels[probe_idx]

        for source in sources:
            p = SOURCE_INDIVIDUATION[source]
            enrol_text = reg.caption_embeddings(p, per_image=False)  # (num_ids, D)
            res = zero_shot_enrolment(
                enrol_text, reg.ids, probe_emb, probe_ids, ks=(1, 5, 10), seed=seed
            )
            results[source]["EER"].append(res.eer)
            results[source]["AUC"].append(res.auc)
            results[source]["Rank-1"].append(res.rank_k[1])

    table = {}
    for source in sources:
        table[source] = {
            metric: _agg(vals) for metric, vals in results[source].items()
        }
    return table


def _modal_attr(imgs, keys):
    """Majority-vote attribute vector for one identity (dict form)."""
    out = {}
    for k in keys:
        vals = [int(s.attributes.get(k, 0)) for s in imgs]
        out[k] = 1 if sum(vals) * 2 >= len(vals) else 0
    return out


def run_real(args) -> dict:
    """E1 on real data, repeated over identity-disjoint open-set splits."""
    from individuatenet.utils import load_config
    from individuatenet.data.real import load_dataset
    from individuatenet.data.captions import build_captions, _ATTR_PHRASES
    from individuatenet.models.encoders import FrozenEncoders

    cfg = load_config(args.config)
    ds = list(load_dataset(cfg))
    encoders = FrozenEncoders(
        backbone=cfg.encoders.backbone,
        pretrained=cfg.encoders.pretrained,
        device=cfg.get("device", "cpu"),
        offline=cfg.encoders.get("offline", False),
    )

    base_seed = args.seed if args.seed is not None else cfg.get("seed", 0)
    seeds = list(getattr(cfg.eval, "seeds", [base_seed])) if getattr(args, "real_seeds", None) is None else args.real_seeds
    if args.seed is not None:
        seeds = [args.seed]

    rich_caps = None
    if getattr(args, "rich_captions", None):
        rich_caps = json.loads(Path(args.rich_captions).read_text(encoding="utf-8"))

    collected = {}
    for seed in seeds:
        set_seed(seed)
        rng = np.random.default_rng(seed)

        by_id: dict = {}
        for s in ds:
            by_id.setdefault(s.identity, []).append(s)
        ids = [i for i, v in by_id.items() if len(v) >= args.min_imgs]
        rng.shuffle(ids)
        if args.max_ids:
            ids = ids[: args.max_ids]

        attr_keys: list = []
        for i in ids:
            cand = [k for k in _ATTR_PHRASES if k in by_id[i][0].attributes]
            if cand:
                attr_keys = cand
                break
        if not attr_keys:
            attr_keys = ["Male"]

        ctx_imgs: dict = {}
        probe_paths, probe_ids = [], []
        for i in ids:
            imgs = list(by_id[i])
            rng.shuffle(imgs)
            n_probe = min(args.max_probe_per_id, max(1, len(imgs) // 2))
            ctx_imgs[i] = imgs[n_probe:] or imgs
            probe_paths.extend(s.image_path for s in imgs[:n_probe])
            probe_ids.extend(i for _ in imgs[:n_probe])

        probe_emb = encoders.encode_image(probe_paths)
        probe_ids_arr = np.asarray(probe_ids)
        enrol_attrs = {i: _modal_attr(ctx_imgs[i], attr_keys) for i in ids}
        freq = {k: float(np.mean([enrol_attrs[i][k] for i in ids])) for k in attr_keys}

        sources = ["attribute", "discriminative", "rich"]
        gen_caps = None
        if getattr(args, "generator_ckpt", None):
            from individuatenet.models.generator import generate_captions, load_generator
            ctx = np.stack([
                encoders.encode_image([s.image_path for s in ctx_imgs[i]]).mean(axis=0)
                for i in ids
            ])
            gmodel = load_generator(args.generator_ckpt, device=cfg.get("device", "cpu"))
            gcaps = generate_captions(
                gmodel,
                ctx,
                device=cfg.get("device", "cpu"),
                max_new_tokens=cfg.generator.get("max_new_tokens", 40),
            )
            gen_caps = dict(zip(ids, gcaps))
            sources.append("generated")

        for source in sources:
            captions = []
            for i in ids:
                modal = enrol_attrs[i]
                if source == "generated":
                    cap = gen_caps[i]
                elif source == "discriminative":
                    active = [k for k in attr_keys if modal[k] == 1]
                    active.sort(key=lambda k: freq[k])
                    cap = build_captions(modal, "discriminative", distinctive_keys=active[: args.distinctive_k])
                elif source == "rich":
                    free_text = None
                    if rich_caps is not None:
                        for s in ctx_imgs[i]:
                            key = Path(str(s.image_path)).name
                            if key in rich_caps:
                                free_text = rich_caps[key]
                                break
                    cap = build_captions(modal, "rich", free_text=free_text)
                else:
                    cap = build_captions(modal, source)
                captions.append(cap)

            gallery = encoders.encode_text(captions)
            res = zero_shot_enrolment(
                gallery, ids, probe_emb, probe_ids_arr,
                ks=tuple(args.ks), seed=seed,
            )
            for name, value in (("EER", res.eer), ("AUC", res.auc), ("Rank-1", res.rank_k[1])):
                collected.setdefault(source, {}).setdefault(name, []).append(float(value))
            collected.setdefault(source, {}).setdefault("AUC_CI_low", []).append(float(res.auc_ci[0]))
            collected.setdefault(source, {}).setdefault("AUC_CI_high", []).append(float(res.auc_ci[1]))

            print(f"seed={seed:2d} {source:>14}  EER={100*res.eer:6.2f}  "
                  f"AUC={res.auc:.3f}  Rank-1={100*res.rank_k[1]:6.2f}  "
                  f"(probes={res.n_probes}, gallery={res.n_gallery})")

    table = {}
    for source, metrics in collected.items():
        table[source] = {
            metric: (float(np.mean(values)), float(np.std(values, ddof=1)))
            if len(values) > 1 else (float(values[0]), 0.0)
            for metric, values in metrics.items()
            if metric in ("EER", "AUC", "Rank-1")
        }

    if encoders.offline:
        print("\n[warning] encoders ran OFFLINE (hashing fallback): numbers are "
              "pipeline-only, not meaningful. Set encoders.offline=false with "
              "open_clip available on the cluster for real metrics.")
    return table


def _print_markdown(table: dict) -> str:
    lines = ["| Caption source | EER (%) | AUC | Rank-1 (%) |",
             "|---|---|---|---|"]
    for source, metrics in table.items():
        eer_m, eer_s = metrics["EER"]
        auc_m, auc_s = metrics["AUC"]
        r1_m, r1_s = metrics["Rank-1"]
        lines.append(
            f"| {source} | {100*eer_m:.2f} +/- {100*eer_s:.2f} | "
            f"{auc_m:.3f} +/- {auc_s:.3f} | {100*r1_m:.2f} +/- {100*r1_s:.2f} |"
        )
    md = "\n".join(lines)
    print(md)
    return md


def main() -> None:
    ap = argparse.ArgumentParser(description="E1 zero-shot enrolment main table.")
    ap.add_argument("--synthetic", action="store_true", default=True)
    ap.add_argument("--config", type=str, default=None)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--n_ids", type=int, default=200)
    ap.add_argument("--imgs_per_id", type=int, default=20)
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--attr_dim", type=int, default=16)
    ap.add_argument("--test_frac", type=float, default=0.5)
    ap.add_argument("--out", type=str, default="results/e1_synthetic.json")
    # real (--config) knobs
    ap.add_argument("--min_imgs", type=int, default=4,
                    help="keep identities with at least this many images")
    ap.add_argument("--max_ids", type=int, default=0,
                    help="cap number of unseen identities (0 = all)")
    ap.add_argument("--max_probe_per_id", type=int, default=10)
    ap.add_argument("--distinctive_k", type=int, default=3)
    ap.add_argument("--ks", type=int, nargs="+", default=[1, 5, 10])
    ap.add_argument("--generator_ckpt", type=str, default=None,
                    help="real path: add a 'generated' source from a trained checkpoint")
    ap.add_argument("--dump_captions", type=int, default=0,
                    help="print the first N generated captions (safety audit) before scoring")
    ap.add_argument("--seed", type=int, default=None,
                    help="override cfg.seed (real path): varies the ctx/probe split per run")
    ap.add_argument("--rich_captions", type=str, default=None,
                    help="real path: JSON {image_path: caption} from scripts/caption_vlm.py; "
                         "makes the 'rich' source a genuine free-text VLM baseline")
    ap.add_argument("--real_seeds", type=int, nargs="+", default=None,
                    help="real path: identity-disjoint seeds; defaults to cfg.eval.seeds")
    args = ap.parse_args()

    if args.config:
        print(f"\nE1 -- zero-shot enrolment (real: {args.config})\n")
        table = run_real(args)
        args.out = args.out.replace("synthetic", "real")
    else:
        table = run_synthetic(args)
        print("\nE1 -- zero-shot enrolment (synthetic regime)\n")
    _print_markdown(table)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(table, indent=2), encoding="utf-8")
    print(f"\nsaved -> {out}")


if __name__ == "__main__":
    main()
