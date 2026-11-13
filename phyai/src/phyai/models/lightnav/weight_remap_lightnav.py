"""LightNav-0 checkpoint weight remapping."""

from __future__ import annotations


def lightnav_weight_remap(name: str) -> str | None:
    """Drop the duplicate tied LM-head key from LightNav checkpoints.

    PhyAI's Qwen3-VL model ties ``lm_head.weight`` to
    ``model.language_model.embed_tokens.weight`` when the config enables tied
    word embeddings. LightNav stores both checkpoint keys, so the LM-head copy
    is intentionally skipped after the embedding key has been loaded.
    """

    if name == "lm_head.weight":
        return None
    return name


__all__ = ["lightnav_weight_remap"]
