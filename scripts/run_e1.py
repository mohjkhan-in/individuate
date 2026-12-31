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
import hashlib
import json
import os
import time
from pathlib import Path

import _bootstrap  # noqa: F401

import numpy as np

from individuatenet.data.synthetic import SOURCE_INDIVIDUATION, make_regime, split_context_probe
from individuatenet.eval import zero_shot_enrolment
from individuatenet.utils import expand_ckpts, set_seed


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


def _fmt_t(sec: float) -> str:
    sec = int(max(0, sec))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h{m:02d}m{s:02d}s" if h else f"{m}m{s:02d}s"


class _Tick:
    """Throttled progress line with elapsed time and ETA."""

    def __init__(self, label: str, total: int, every: float = 20.0):
        self.label, self.total, self.every = label, max(1, total), every
        self.t0 = self.last = time.time()
        self.n = 0

    def step(self, k: int = 1) -> None:
        self.n += k
        now = time.time()
        if self.n >= self.total or now - self.last >= self.every:
            self.last = now
            el = now - self.t0
            eta = el / self.n * (self.total - self.n)
            print(f"    [{self.label}] {self.n}/{self.total} "
                  f"({100 * self.n / self.total:.0f}%)  elapsed {_fmt_t(el)}  "
                  f"ETA {_fmt_t(eta)}", flush=True)


def _encode_images(encoders, paths, bs: int, label: str):
    """Mini-batched image encode with progress/ETA (one giant forward pass OOMs)."""
    if not paths:
        return np.zeros((0, encoders.dim), dtype=np.float32)
    tick = _Tick(label, len(paths))
    chunks = []
    for i in range(0, len(paths), bs):
        chunk = paths[i:i + bs]
        chunks.append(encoders.encode_image(chunk))
        tick.step(len(chunk))
    return np.concatenate(chunks, axis=0)


def _atomic_write(path: Path, write_fn) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    write_fn(tmp)
    os.replace(tmp, path)


def _save_state(path: Path, state: dict) -> None:
    _atomic_write(path, lambda t: t.write_text(json.dumps(state), encoding="utf-8"))


def _save_cache(path: Path, cache: dict) -> None:
    def _w(t):
        with open(t, "wb") as f:
            np.savez(f, **cache)
    _atomic_write(path, _w)


def _fingerprint(args) -> str:
    """Hash of everything (except the checkpoints) that changes the numbers."""
    cfg_bytes = Path(args.config).read_bytes()
    rich = getattr(args, "rich_captions", None)
    rich_bytes = Path(rich).read_bytes() if rich else b""
    key = {
        "cfg": hashlib.sha1(cfg_bytes).hexdigest(),
        "rich": hashlib.sha1(rich_bytes).hexdigest(),
        "min_imgs": args.min_imgs, "max_ids": args.max_ids,
        "max_probe_per_id": args.max_probe_per_id,
        "distinctive_k": args.distinctive_k, "ks": list(args.ks),
        "max_ctx_per_id": getattr(args, "max_ctx_per_id", 0),
    }
    return hashlib.sha1(json.dumps(key, sort_keys=True).encode()).hexdigest()[:10]


def run_real(args) -> dict:
    """E1 on real data, repeated over identity-disjoint open-set splits.

    Resumable: every finished (seed, source) result is written to
    ``<out>.state.json`` and the expensive image embeddings to ``<out>.cache/``;
    re-running the same command skips finished work. New checkpoints just add
    sources. Use --no_resume to start over.
    """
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
    from individuatenet.data.captions import make_rich_lookup
    rich_lookup = make_rich_lookup(rich_caps) if rich_caps is not None else None

    # resolve checkpoints up front so a bad path fails before any encoding work
    ckpts = expand_ckpts(getattr(args, "generator_ckpt", None))
    if ckpts:
        print("generator checkpoints:")
        for label, path in ckpts.items():
            print(f"  {label:>28} <- {path}")

    dev = cfg.get("device", "cpu")
    img_bs = getattr(args, "img_batch", 64)
    no_resume = getattr(args, "no_resume", False)
    ckpt_sig = {}
    for label, path in ckpts.items():
        st = Path(path).stat()
        ckpt_sig[label] = f"{path}|{st.st_size}|{st.st_mtime_ns}"

    fp = _fingerprint(args)
    out_path = Path(args.out.replace("synthetic", "real"))
    state_path = out_path.with_suffix(".state.json")
    cache_dir = out_path.parent / f"{out_path.stem}.cache"
    state = {"fp": fp, "done": {}}
    if no_resume:
        print("[resume] disabled (--no_resume): starting fresh")
    elif state_path.exists():
        try:
            prev = json.loads(state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            prev = {}
        if prev.get("fp") == fp:
            state = prev
            print(f"[resume] {len(state['done'])} finished (seed, source) results "
                  f"loaded from {state_path}")
        else:
            print("[resume] settings changed since the saved state: starting fresh")
    done = state["done"]

    all_sources = ["attribute", "discriminative", "rich"] + list(ckpts)

    def _is_done(seed, source) -> bool:
        e = done.get(f"{seed}|{source}")
        return e is not None and e.get("sig", "") == ckpt_sig.get(source, "")

    run_t0 = time.time()
    seeds_run = 0
    for si, seed in enumerate(seeds):
        if all(_is_done(seed, s) for s in all_sources):
            print(f"seed={seed}: all {len(all_sources)} sources already done -> skipped")
            continue
        print(f"\n=== seed {seed} ({si + 1}/{len(seeds)}) ===", flush=True)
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

        cache_path = cache_dir / f"seed{seed}_{fp}.npz"
        cache: dict = {}
        if cache_path.exists() and not no_resume:
            try:
                cache = dict(np.load(cache_path))
            except Exception:  # corrupt/partial cache: just recompute
                cache = {}
        if "ctx" in cache and cache["ctx"].shape[0] != len(ids):
            cache.pop("ctx")
        if "probe_emb" in cache and cache["probe_emb"].shape[0] == len(probe_paths):
            probe_emb = cache["probe_emb"]
            print(f"    probe embeddings loaded from cache ({len(probe_paths)} images)")
        else:
            probe_emb = _encode_images(encoders, probe_paths, img_bs,
                                       f"seed {seed} probe images")
            cache["probe_emb"] = probe_emb
            _save_cache(cache_path, cache)
        probe_ids_arr = np.asarray(probe_ids)
        enrol_attrs = {i: _modal_attr(ctx_imgs[i], attr_keys) for i in ids}
        freq = {k: float(np.mean([enrol_attrs[i][k] for i in ids])) for k in attr_keys}

        max_ctx = getattr(args, "max_ctx_per_id", 0)
        n_total = len(all_sources)
        for source in all_sources:
            if _is_done(seed, source):
                continue
            t_src = time.time()
            gen_caps: dict = {}
            if source in ckpts:
                if "ctx" not in cache:
                    sel = [list(ctx_imgs[i])[:max_ctx] if max_ctx else list(ctx_imgs[i])
                           for i in ids]
                    flat = [s.image_path for imgs in sel for s in imgs]
                    emb = _encode_images(encoders, flat, img_bs,
                                         f"seed {seed} context images")
                    offs = np.cumsum([0] + [len(imgs) for imgs in sel])
                    cache["ctx"] = np.stack([
                        emb[offs[k]:offs[k + 1]].mean(axis=0) for k in range(len(ids))
                    ])
                    _save_cache(cache_path, cache)
                from individuatenet.models.generator import generate_captions, load_generator
                print(f"    [{source}] generating captions for {len(ids)} identities ...",
                      flush=True)
                gmodel = load_generator(ckpts[source], device=dev)
                gcaps = generate_captions(
                    gmodel, cache["ctx"], device=dev,
                    max_new_tokens=cfg.generator.get("max_new_tokens", 40),
                )
                gen_caps = dict(zip(ids, gcaps))
                del gmodel  # free memory between checkpoints

            captions = []
            for i in ids:
                modal = enrol_attrs[i]
                if source in ckpts:
                    cap = gen_caps[i]
                elif source == "discriminative":
                    active = [k for k in attr_keys if modal[k] == 1]
                    active.sort(key=lambda k: freq[k])
                    cap = build_captions(modal, "discriminative", distinctive_keys=active[: args.distinctive_k])
                elif source == "rich":
                    free_text = None
                    if rich_lookup is not None:
                        for s in ctx_imgs[i]:
                            free_text = rich_lookup(s.image_path)
                            if free_text:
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
            done[f"{seed}|{source}"] = {
                "sig": ckpt_sig.get(source, ""),
                "metrics": {
                    "EER": float(res.eer), "AUC": float(res.auc),
                    "Rank-1": float(res.rank_k[1]),
                    "AUC_CI_low": float(res.auc_ci[0]), "AUC_CI_high": float(res.auc_ci[1]),
                },
                "n_probes": int(res.n_probes), "n_gallery": int(res.n_gallery),
                "captions": [str(c) for c in captions],
            }
            _save_state(state_path, state)

            n_done = sum(_is_done(seed, s) for s in all_sources)
            print(f"seed={seed:2d} {source:>20}  EER={100*res.eer:6.2f}  "
                  f"AUC={res.auc:.3f}  Rank-1={100*res.rank_k[1]:6.2f}  "
                  f"(probes={res.n_probes}, gallery={res.n_gallery})  "
                  f"[{n_done}/{n_total} sources, {_fmt_t(time.time() - t_src)}]", flush=True)

        seeds_run += 1
        left = [sd for sd in seeds[si + 1:]
                if not all(_is_done(sd, s) for s in all_sources)]
        el = time.time() - run_t0
        print(f"[overall] seed {seed} complete; {len(left)} seed(s) left; elapsed "
              f"{_fmt_t(el)}; ETA ~{_fmt_t(el / seeds_run * len(left))}", flush=True)

    collected: dict = {}
    for seed in seeds:
        for source in all_sources:
            for name, value in done[f"{seed}|{source}"]["metrics"].items():
                collected.setdefault(source, {}).setdefault(name, []).append(float(value))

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
    ap.add_argument("--generator_ckpt", type=str, nargs="+", default=None,
                    help="real path: one or more checkpoints (files, globs, or dirs of *.pt); "
                         "each adds a 'generated' source (labelled generated:<name> when >1)")
    ap.add_argument("--no_resume", action="store_true",
                    help="real path: ignore <out>.state.json / <out>.cache and recompute everything")
    ap.add_argument("--img_batch", type=int, default=64,
                    help="real path: image-encode mini-batch size (lower if CUDA OOM)")
    ap.add_argument("--max_ctx_per_id", type=int, default=0,
                    help="real path: cap context images per identity when computing the "
                         "generator's context embedding (0 = all; lower = faster, changes results)")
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
