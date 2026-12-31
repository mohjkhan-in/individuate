"""Re-score the captions saved by ``run_e1.py`` under a different encoder and/or a
caption-dose sweep, WITHOUT regenerating captions or retraining anything.

``run_e1.py`` stores, in ``<out>.state.json``, every (seed, source) caption list.
This script rebuilds the identical identity/probe split (it recomputes the run_e1
fingerprint and refuses to run on a mismatch), re-encodes the probes and captions,
and scores them. Two experiments, both cluster-only (need torch + open_clip + data):

1. Encoder transfer (``--backbone ViT-B-16-SigLIP --pretrained webli``): captions
   were produced by a generator trained against OpenCLIP B/32; here the *matcher*
   is a different, frozen image-text model. Shows the gain is not specific to the
   encoder used in the reward.
2. Caption-dose sweep (``--doses 0 0.25 0.5 0.75 1``): a fraction p of identities
   (nested, chosen by a stable hash so p-sets are subsets of larger p-sets) get
   the informative caption (``--dose_top``, default generated) and the rest the
   weak one (``--dose_base``, default attribute). Plots enrolment vs p.

Pass the SAME --config/--min_imgs/--max_ids/--max_probe_per_id/--distinctive_k/
--ks/--max_ctx_per_id/--rich_captions you gave run_e1.py.

Example (SigLIP transfer + dose, 300-identity protocol):
  python scripts/run_e1.py --config configs/vggface2.yaml --max_ids 300 --real_seeds 0 1 2 \\
      --generator_ckpt $HOME/inet_ckpt/vggface2/generator.pt \\
      --rich_captions results/rich_vggface2.json --out results/e1_vgg300.json
  python scripts/eval_from_state.py --config configs/vggface2.yaml --max_ids 300 \\
      --rich_captions results/rich_vggface2.json --state results/e1_vgg300.state.json \\
      --backbone ViT-B-16-SigLIP --pretrained webli --out results/e6_siglip_vgg300.json
  python scripts/eval_from_state.py --config configs/vggface2.yaml --max_ids 300 \\
      --rich_captions results/rich_vggface2.json --state results/e1_vgg300.state.json \\
      --doses 0 0.1 0.25 0.5 0.75 1 --out results/e7_dose_vgg300.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import _bootstrap  # noqa: F401

import numpy as np

from individuatenet.eval import zero_shot_enrolment
from individuatenet.utils import set_seed


def dose_captions(ids, base_caps, top_caps, p: float, salt: str = "dose"):
    """Nested dose: identity i gets the top caption iff hash(salt, i) < p.

    The hash makes the selected set at p a subset of the set at any p' > p."""
    out = []
    for i, b, t in zip(ids, base_caps, top_caps):
        h = int(hashlib.md5(f"{salt}|{i}".encode()).hexdigest()[:8], 16) / 16 ** 8
        out.append(t if h < p else b)
    return out


def _split(by_id, seed, args):
    """Identical to run_e1.run_real's per-seed split (same rng call order)."""
    rng = np.random.default_rng(seed)
    ids = [i for i, v in by_id.items() if len(v) >= args.min_imgs]
    rng.shuffle(ids)
    if args.max_ids:
        ids = ids[: args.max_ids]
    probe_paths, probe_ids = [], []
    for i in ids:
        imgs = list(by_id[i])
        rng.shuffle(imgs)
        n_probe = min(args.max_probe_per_id, max(1, len(imgs) // 2))
        probe_paths.extend(s.image_path for s in imgs[:n_probe])
        probe_ids.extend(i for _ in imgs[:n_probe])
    return ids, probe_paths, np.asarray(probe_ids)


def _encode_images(encoders, paths, bs):
    chunks = []
    for k in range(0, len(paths), bs):
        chunks.append(encoders.encode_image(paths[k:k + bs]))
        if (k // bs) % 20 == 0:
            print(f"    encoded {min(k + bs, len(paths))}/{len(paths)} probe images",
                  flush=True)
    return np.concatenate(chunks, axis=0)


def _score(gallery, ids, probe_emb, probe_ids, ks, seed):
    r = zero_shot_enrolment(gallery, ids, probe_emb, probe_ids, ks=tuple(ks), seed=seed)
    return {"EER": float(r.eer), "AUC": float(r.auc), "Rank-1": float(r.rank_k[1])}


def _agg(rows):
    out = {}
    for m in ("EER", "AUC", "Rank-1"):
        v = [r[m] for r in rows]
        out[m] = (float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Re-score run_e1 captions (encoder transfer / dose).")
    ap.add_argument("--config", required=True)
    ap.add_argument("--state", required=True, help="<out>.state.json written by run_e1.py")
    ap.add_argument("--out", default="results/e6_from_state.json")
    ap.add_argument("--backbone", default=None, help="open_clip model name (default: cfg)")
    ap.add_argument("--pretrained", default=None, help="open_clip weights tag (default: cfg)")
    ap.add_argument("--doses", type=float, nargs="*", default=None,
                    help="fractions of identities given the informative caption")
    ap.add_argument("--dose_base", default="attribute")
    ap.add_argument("--dose_top", default=None,
                    help="informative source (default: the first generator source)")
    ap.add_argument("--img_batch", type=int, default=64)
    # must match the run_e1.py invocation (they enter its fingerprint / split)
    ap.add_argument("--min_imgs", type=int, default=4)
    ap.add_argument("--max_ids", type=int, default=0)
    ap.add_argument("--max_probe_per_id", type=int, default=10)
    ap.add_argument("--distinctive_k", type=int, default=3)
    ap.add_argument("--ks", type=int, nargs="+", default=[1, 5, 10])
    ap.add_argument("--max_ctx_per_id", type=int, default=0)
    ap.add_argument("--rich_captions", default=None)
    args = ap.parse_args()

    import run_e1
    from individuatenet.utils import load_config
    from individuatenet.data.real import load_dataset
    from individuatenet.models.encoders import FrozenEncoders

    state = json.loads(Path(args.state).read_text(encoding="utf-8"))
    fp = run_e1._fingerprint(args)
    if state.get("fp") != fp:
        raise SystemExit(
            f"fingerprint mismatch: state {state.get('fp')} vs args {fp}. Pass the same "
            "--config/--min_imgs/--max_ids/--max_probe_per_id/--distinctive_k/--ks/"
            "--max_ctx_per_id/--rich_captions as the run_e1.py run that wrote the state."
        )
    done = state["done"]
    seeds = sorted({int(k.split("|")[0]) for k in done})
    sources = []
    for k in done:
        s = k.split("|", 1)[1]
        if s not in sources:
            sources.append(s)
    gen_sources = [s for s in sources if s not in ("attribute", "discriminative", "rich")]
    top = args.dose_top or (gen_sources[0] if gen_sources else "rich")
    print(f"[state] seeds={seeds} sources={sources}")

    cfg = load_config(args.config)
    backbone = args.backbone or cfg.encoders.backbone
    pretrained = args.pretrained or cfg.encoders.pretrained
    enc = FrozenEncoders(backbone=backbone, pretrained=pretrained,
                         device=cfg.get("device", "cpu"), offline=False)
    if enc.offline:
        raise SystemExit(f"encoder {backbone}/{pretrained} failed to load (would hash); aborting.")
    print(f"[encoder] {backbone}/{pretrained} dim={enc.dim}")

    ds = list(load_dataset(cfg))
    by_id: dict = {}
    for s in ds:
        by_id.setdefault(s.identity, []).append(s)

    per_source = {s: [] for s in sources}
    per_dose = {}
    for seed in seeds:
        set_seed(seed)
        ids, probe_paths, probe_ids = _split(by_id, seed, args)
        caps = {s: done[f"{seed}|{s}"]["captions"] for s in sources if f"{seed}|{s}" in done}
        for s, c in caps.items():
            if len(c) != len(ids):
                raise SystemExit(f"seed {seed} source {s}: {len(c)} captions vs {len(ids)} ids "
                                 "(split mismatch)")
        if "rich" in caps and "attribute" in caps:
            diff = sum(a != b for a, b in zip(caps["rich"], caps["attribute"]))
            print(f"[seed {seed}] rich differs from attribute for {diff}/{len(ids)} identities"
                  + ("  <-- rich coverage is low; 'rich' is mostly the attribute fallback"
                     if diff < 0.5 * len(ids) else ""))
        print(f"=== seed {seed}: {len(ids)} identities, {len(probe_paths)} probes ===", flush=True)
        probe_emb = _encode_images(enc, probe_paths, args.img_batch)

        for s, c in caps.items():
            per_source[s].append(_score(enc.encode_text(c), ids, probe_emb, probe_ids,
                                        args.ks, seed))
            m = per_source[s][-1]
            print(f"seed={seed} {s:>20}  EER={100*m['EER']:6.2f}  AUC={m['AUC']:.3f}  "
                  f"Rank-1={100*m['Rank-1']:6.2f}", flush=True)

        if args.doses:
            base, topc = caps[args.dose_base], caps[top]
            for p in args.doses:
                g = enc.encode_text(dose_captions(ids, base, topc, p))
                per_dose.setdefault(p, []).append(_score(g, ids, probe_emb, probe_ids,
                                                         args.ks, seed))
                m = per_dose[p][-1]
                print(f"seed={seed} dose p={p:4.2f} ({args.dose_base}->{top})  "
                      f"EER={100*m['EER']:6.2f}  AUC={m['AUC']:.3f}", flush=True)

    result = {
        "encoder": f"{backbone}/{pretrained}",
        "n_seeds": len(seeds),
        "sources": {s: _agg(r) for s, r in per_source.items() if r},
    }
    print("\n| Caption source | EER (%) | AUC | Rank-1 (%) |\n|---|---|---|---|")
    for s, a in result["sources"].items():
        print(f"| {s} | {100*a['EER'][0]:.2f} +/- {100*a['EER'][1]:.2f} | "
              f"{a['AUC'][0]:.3f} +/- {a['AUC'][1]:.3f} | "
              f"{100*a['Rank-1'][0]:.2f} +/- {100*a['Rank-1'][1]:.2f} |")
    if args.doses:
        result["dose"] = {"base": args.dose_base, "top": top,
                          "points": {str(p): _agg(r) for p, r in per_dose.items()}}
        print(f"\n| p ({args.dose_base}->{top}) | EER (%) | AUC |\n|---|---|---|")
        for p, r in per_dose.items():
            a = _agg(r)
            print(f"| {p:.2f} | {100*a['EER'][0]:.2f} +/- {100*a['EER'][1]:.2f} | "
                  f"{a['AUC'][0]:.3f} +/- {a['AUC'][1]:.3f} |")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"\nsaved -> {out}")


if __name__ == "__main__":
    main()
