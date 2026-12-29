"""Resolve one or many generator checkpoints into labelled caption sources."""

from __future__ import annotations

import glob
from pathlib import Path


def expand_ckpts(specs) -> dict:
    """Resolve ``--generator_ckpt`` specs into an ordered ``{label: path}`` dict.

    Each spec may be a file, a glob pattern, or a directory (searched
    recursively for ``*.pt``). A single checkpoint keeps the legacy label
    ``generated``; several get ``generated:<name>``, where ``<name>`` is the file
    stem or, when stems collide (e.g. many ``generator.pt``), the parent dir.
    Raises FileNotFoundError if a spec matches nothing.
    """
    if isinstance(specs, (str, Path)):
        specs = [specs]
    paths: list = []
    for spec in specs or []:
        p = Path(spec).expanduser()
        if p.is_dir():
            found = sorted(str(q) for q in p.rglob("*.pt"))
        else:
            found = sorted(glob.glob(str(p))) or ([str(p)] if p.exists() else [])
        if not found:
            raise FileNotFoundError(f"no checkpoint matches: {spec}")
        paths.extend(f for f in found if f not in paths)
    if len(paths) == 1:
        return {"generated": paths[0]}
    stems = [Path(p).stem for p in paths]
    use_parent = len(set(stems)) < len(stems)
    labels: dict = {}
    for p in paths:
        pp = Path(p)
        name = pp.parent.name if use_parent else pp.stem
        label, n = f"generated:{name}", 2
        while label in labels:
            label, n = f"generated:{name}_{n}", n + 1
        labels[label] = p
    return labels
