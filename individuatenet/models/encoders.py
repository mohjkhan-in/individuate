"""Frozen image/text encoders (open_clip / FaRL) with an offline fallback.

`FrozenEncoders` exposes `encode_image(paths)` and `encode_text(strings)`
returning L2-normalised embeddings in a shared space. On the cluster it wraps
open_clip; with no torch / no download (or `INET_OFFLINE=1`) it falls back to a
deterministic hashing encoder so pipelines still run (embeddings are meaningless
but shaped correctly — use the synthetic regime for meaningful offline numbers).
"""

from __future__ import annotations

import hashlib
import os
from typing import List, Sequence

import numpy as np


def _hash_vector(text: str, dim: int) -> np.ndarray:
    """Deterministic pseudo-embedding from a string (offline fallback only)."""
    out = np.zeros(dim, dtype=np.float64)
    for token in text.lower().split():
        h = int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16)
        rng = np.random.default_rng(h % (2 ** 32))
        out += rng.standard_normal(dim)
    norm = np.linalg.norm(out)
    return out / norm if norm > 0 else out


def usable_device(device: str) -> str:
    """Return ``device`` if it can really run kernels, else ``"cpu"``.

    ``torch.cuda.is_available()`` is True on old GPUs (e.g. GTX 1080 Ti, sm_61)
    whose compute capability the installed torch build no longer ships kernels
    for; the first CUDA op then dies with "no kernel image is available". We
    compare the device capability against ``torch.cuda.get_arch_list()`` and fall
    back to CPU. Override with env ``INET_DEVICE`` (e.g. ``cpu``).
    """
    device = os.environ.get("INET_DEVICE", device)
    if not (isinstance(device, str) and device.startswith("cuda")):
        return device
    import warnings

    try:
        import torch

        if not torch.cuda.is_available():
            warnings.warn(f"CUDA requested ('{device}') but unavailable -> using CPU")
            return "cpu"
        idx = torch.device(device).index or 0
        major, minor = torch.cuda.get_device_capability(idx)
        cap = major * 10 + minor
        archs = torch.cuda.get_arch_list()
        sm = {int(a[3:].split("_")[0]) for a in archs if a.startswith("sm_")}
        ptx = {int(a[8:]) for a in archs if a.startswith("compute_")}
        if cap in sm or any(p <= cap for p in ptx):
            return device
        warnings.warn(
            f"GPU sm_{cap} not supported by this torch build ({archs}) -> using CPU"
        )
        return "cpu"
    except Exception:  # noqa: BLE001 - never fail device selection
        return device


class FrozenEncoders:
    def __init__(
        self,
        backbone: str = "ViT-B-32-quickgelu",
        pretrained: str = "openai",
        device: str = "cpu",
        dim: int = 512,
        offline: bool | None = None,
        batch_size: int = 64,
    ):
        self.backbone = backbone
        self.pretrained = pretrained
        self.device = usable_device(device)
        self.dim = dim
        self.batch_size = int(os.environ.get("INET_ENC_BATCH", batch_size))
        self.offline = (
            offline if offline is not None else os.environ.get("INET_OFFLINE") == "1"
        )
        self._model = None
        self._tokenizer = None
        self._preprocess = None
        if not self.offline:
            self._try_load()

    def _try_load(self) -> None:
        try:
            import open_clip
            import torch

            model, _, preprocess = open_clip.create_model_and_transforms(
                self.backbone, pretrained=self.pretrained
            )
            model.eval().to(self.device)
            self._model = model
            self._tokenizer = open_clip.get_tokenizer(self.backbone)
            self._preprocess = preprocess
            self._torch = torch
            # dim via a probe forward: text_projection is a Parameter for CLIP but an
            # nn.Linear (no .shape) for SigLIP-style towers.
            with torch.no_grad():
                self.dim = int(
                    model.encode_text(self._tokenizer(["a face"]).to(self.device)).shape[-1]
                )
        except Exception as exc:  # noqa: BLE001 - any failure -> offline fallback
            import warnings

            warnings.warn(
                f"open_clip load failed for {self.backbone}/{self.pretrained} ({exc!r}); "
                "falling back to meaningless HASHING embeddings"
            )
            self.offline = True

    # -- text -----------------------------------------------------------------
    def encode_text(self, texts: Sequence[str]) -> np.ndarray:
        if self.offline or self._model is None:
            return np.stack([_hash_vector(t, self.dim) for t in texts])
        torch = self._torch
        texts = list(texts)
        out: List[np.ndarray] = []
        with torch.no_grad():
            for i in range(0, len(texts), self.batch_size):
                chunk = texts[i : i + self.batch_size]
                tokens = self._tokenizer(chunk).to(self.device)
                feats = self._model.encode_text(tokens)
                feats = feats / feats.norm(dim=-1, keepdim=True)
                out.append(feats.cpu().numpy())
        return np.concatenate(out, axis=0)

    # -- image ----------------------------------------------------------------
    def encode_image(self, image_paths: Sequence[str]) -> np.ndarray:
        if self.offline or self._model is None:
            return np.stack([_hash_vector(p, self.dim) for p in image_paths])
        torch = self._torch
        from PIL import Image

        image_paths = list(image_paths)
        out: List[np.ndarray] = []
        with torch.no_grad():
            for i in range(0, len(image_paths), self.batch_size):
                chunk = image_paths[i : i + self.batch_size]
                batch = torch.stack(
                    [self._preprocess(Image.open(p).convert("RGB")) for p in chunk]
                ).to(self.device)
                feats = self._model.encode_image(batch)
                feats = feats / feats.norm(dim=-1, keepdim=True)
                out.append(feats.cpu().numpy())
        return np.concatenate(out, axis=0)
