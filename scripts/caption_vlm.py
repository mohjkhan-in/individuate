"""Precompute free-text VLM captions for a real dataset (the ``rich`` E1 baseline).

Runs a frozen image-captioning VLM (BLIP by default) over each identity's images
and writes ``{image_path: caption}`` to JSON. ``run_e1.py --rich_captions <json>``
then uses these as a genuine free-text VLM enrolment baseline for the ``rich``
source, instead of the attribute-text fallback.

The captions are per-image, so ``run_e1`` can pick a caption from a *context*
image of each identity (never a held-out probe) -- no probe leakage, parallel to
how the learned ``generated`` source builds its context.

Cluster-only: needs torch + transformers + Pillow and the images on disk. Writes
incrementally and resumes from an existing ``--out`` file.

Example:
  python scripts/caption_vlm.py --config configs/vggface2.yaml \
    --out results/rich_vggface2.json --min_imgs 6 --max_ids 300 \
    --max_images_per_id 20
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401

from individuatenet.utils import load_config
from individuatenet.data.real import load_dataset


CHAT_PROMPT = (
    "Describe this person's face in one sentence, using only stable facial "
    "features (face shape, eyes, nose, lips, eyebrows, hair, facial hair, skin tone, age). "
    "Do not mention clothing, accessories, background, expression, or names."
)
DEFAULT_MODEL = {
    "blip": "Salesforce/blip-image-captioning-large",
    "chat": "Qwen/Qwen2-VL-2B-Instruct",
}


def _load_captioner(model_name: str, device: str, backend: str = "blip"):
    """Load a frozen captioner + processor.

    backend 'blip': BLIP conditional captioning (the original rich baseline).
    backend 'chat': any instruction-tuned image-text-to-text VLM that ships a chat
    template (Qwen2-VL, SmolVLM, ...), prompted to describe stable facial features.
    """
    if backend == "chat":
        import torch
        from transformers import AutoProcessor

        try:
            from transformers import AutoModelForImageTextToText as _Auto
        except ImportError:  # older transformers
            from transformers import AutoModelForVision2Seq as _Auto
        dtype = torch.float16 if str(device).startswith("cuda") else torch.float32
        proc = AutoProcessor.from_pretrained(model_name)
        proc.tokenizer.padding_side = "left"  # decoder-only batch generation
        model = _Auto.from_pretrained(model_name, torch_dtype=dtype).to(device).eval()
        return proc, model
    from transformers import BlipForConditionalGeneration, BlipProcessor

    proc = BlipProcessor.from_pretrained(model_name)
    model = BlipForConditionalGeneration.from_pretrained(model_name).to(device).eval()
    return proc, model


def _caption_chat(proc, model, images, prompt, max_new_tokens, device):
    msgs = [{"role": "user",
             "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    text = proc.apply_chat_template(msgs, add_generation_prompt=True)
    inputs = proc(text=[text] * len(images), images=images,
                  return_tensors="pt", padding=True).to(device)
    gen = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    gen = gen[:, inputs["input_ids"].shape[1]:]  # drop the prompt tokens
    return proc.batch_decode(gen, skip_special_tokens=True)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Precompute free-text VLM captions (rich E1 baseline)."
    )
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default="results/rich_captions.json")
    ap.add_argument("--backend", choices=["blip", "chat"], default="blip",
                    help="blip = BLIP conditional captioner; chat = instruction-tuned VLM "
                         "(e.g. Qwen/Qwen2-VL-2B-Instruct) prompted for stable facial features")
    ap.add_argument("--model", default=None,
                    help="HF model id (default depends on --backend)")
    ap.add_argument("--prompt", default=None,
                    help="blip: conditional caption prefix ('' = unconditional); "
                         "chat: the instruction (default: stable-facial-features prompt)")
    ap.add_argument("--min_imgs", type=int, default=6,
                    help="only caption identities with at least this many images")
    ap.add_argument("--max_ids", type=int, default=0, help="cap identities (0 = all)")
    ap.add_argument("--max_images_per_id", type=int, default=20,
                    help="cap images captioned per identity (bounds cost)")
    ap.add_argument("--max_new_tokens", type=int, default=40)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--device", default=None,
                    help="override device (default: cfg.device or cuda if available)")
    args = ap.parse_args()

    import torch
    from PIL import Image

    if args.model is None:
        args.model = DEFAULT_MODEL[args.backend]
    if args.prompt is None:
        args.prompt = CHAT_PROMPT if args.backend == "chat" else "a photo of the face of"

    cfg = load_config(args.config)
    device = args.device or cfg.get(
        "device", "cuda" if torch.cuda.is_available() else "cpu"
    )
    ds = load_dataset(cfg)

    by_id: dict = {}
    for s in ds:
        by_id.setdefault(s.identity, []).append(s)
    ids = sorted(i for i, v in by_id.items() if len(v) >= args.min_imgs)
    if args.max_ids:
        ids = ids[: args.max_ids]

    paths: list = []
    for i in ids:
        lim = args.max_images_per_id or None  # 0 -> all images
        imgs = sorted(by_id[i], key=lambda s: s.image_path)[:lim]
        paths.extend(s.image_path for s in imgs)
    print(f"[caption_vlm] {len(ids)} identities, {len(paths)} images "
          f"-> {args.out}  (model={args.model}, device={device})")

    out = Path(args.out)
    caps: dict = {}
    if out.exists():
        caps = json.loads(out.read_text(encoding="utf-8"))
        paths = [p for p in paths if p not in caps]
        print(f"[caption_vlm] resuming: {len(caps)} cached, {len(paths)} remaining")

    proc, model = _load_captioner(args.model, device, args.backend)

    def _flush():
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(caps), encoding="utf-8")

    with torch.no_grad():
        for b in range(0, len(paths), args.batch_size):
            batch = paths[b : b + args.batch_size]
            images = [Image.open(p).convert("RGB") for p in batch]
            if args.backend == "chat":
                decoded = _caption_chat(proc, model, images, args.prompt,
                                        args.max_new_tokens, device)
            else:
                texts = [args.prompt] * len(images) if args.prompt else None
                inputs = proc(images=images, text=texts,
                              return_tensors="pt", padding=True).to(device)
                gen = model.generate(**inputs, max_new_tokens=args.max_new_tokens)
                decoded = proc.batch_decode(gen, skip_special_tokens=True)
            for p, c in zip(batch, decoded):
                caps[p] = c.strip()
            if (b // args.batch_size) % 20 == 0:
                _flush()
                print(f"  {b + len(batch)}/{len(paths)} captioned ...")

    _flush()
    print(f"[caption_vlm] saved {len(caps)} captions -> {out}")


if __name__ == "__main__":
    main()
