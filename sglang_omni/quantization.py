# SPDX-License-Identifier: Apache-2.0
"""SGLang-Omni quantization glue for SGLang-owned quantization.

SGLang owns quantization end-to-end: it parses `quantization_config`,
constructs quantized layers, and executes post-load hooks. This module only
provides the Qwen3-Omni-specific compatibility SGLang cannot infer by itself:
stage-local AutoRound config normalization and FP8 scale preprocessing for
custom weight loaders.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable

if TYPE_CHECKING:
    import torch

# A weight preprocessor maps `(target_name, loaded_weight) -> loaded_weight`.
WeightPreprocessor = Callable[[str, "torch.Tensor"], "torch.Tensor"]


_QUANT_METADATA_KEYS: tuple[str, ...] = ("quantization_config", "compression_config")
_NESTED_QUANT_CONFIG_ATTRS: tuple[str, ...] = (
    "text_config",
    "thinker_config",
    "talker_config",
)
_STAGE_PREFIX_BY_ARCH: dict[str, str] = {
    "Qwen3OmniThinkerForCausalLM": "thinker.",
    "Qwen3ASRForConditionalGeneration": "thinker.",
    "Qwen3OmniTalker": "talker.",
}

__all__ = [
    "resolve_quant_config",
    "quant_method_name",
    "is_autoround_compressed_tensors_mx",
    "is_fp8_block_quant",
    "convert_fp8_weight_scale_inv",
    "get_weight_preprocessor",
    "needs_quant_config_normalization",
    "normalize_quant_config",
    "validate_quant_config",
]

_AUTOROUND_PROVIDER = "auto-round"
_MXFP4_FORMATS: tuple[str, ...] = ("mxfp4",)
_MXFP8_FORMATS: tuple[str, ...] = ("mxfp8",)
_OMNI_TALKER_ARCHES: frozenset[str] = frozenset({"Qwen3OmniTalker"})
_OMNI_THINKER_ARCHES: frozenset[str] = frozenset(
    {
        "Qwen3OmniMoeForConditionalGeneration",
        "Qwen3OmniThinkerForCausalLM",
        "Qwen3ASRForConditionalGeneration",
    }
)
_MXFP4_A4_NORMALIZATION_LOGGED = False


def _to_mutable_dict(quant_config: Any, metadata_key: str) -> dict[str, Any]:
    """Normalize a quantization metadata value to a mutable dict."""
    if isinstance(quant_config, dict):
        return quant_config
    if hasattr(quant_config, "to_dict"):
        quant_dict = quant_config.to_dict()
        if isinstance(quant_dict, dict):
            return quant_dict
    if hasattr(quant_config, "__dict__"):
        return vars(quant_config)
    raise TypeError(
        f"{metadata_key} has unsupported type {type(quant_config).__name__!r}. "
        f"Expected dict or object with to_dict()/__dict__."
    )


def _read_metadata(node: Any, key: str) -> Any:
    """Read `key` off an object- or dict-shaped config node, or `None`."""
    if isinstance(node, dict):
        return node.get(key)
    return getattr(node, key, None)


def resolve_quant_config(config: Any) -> dict[str, Any] | None:
    """Extract a `quantization_config` dict from a root or sub-model config."""
    visited: set[int] = set()

    def _search(node: Any) -> dict[str, Any] | None:
        if node is None or id(node) in visited:
            return None
        visited.add(id(node))

        for key in _QUANT_METADATA_KEYS:
            raw_config = _read_metadata(node, key)
            if raw_config is not None:
                return _to_mutable_dict(raw_config, key)

        for attr in _NESTED_QUANT_CONFIG_ATTRS:
            found = _search(_read_metadata(node, attr))
            if found is not None:
                return found
        return None

    return _search(config)


def quant_method_name(quant_dict: dict[str, Any] | None) -> str | None:
    """Return the checkpoint's normalized quantization method name, or `None`."""
    if not quant_dict:
        return None
    method = quant_dict.get("quant_method")
    if method is None:
        return None
    return str(method).lower().replace("_", "-")


def _is_compressed_tensors(quant_dict: dict[str, Any] | None) -> bool:
    return quant_method_name(quant_dict) == "compressed-tensors"


def _provider_name(quant_dict: dict[str, Any]) -> str:
    return str(quant_dict.get("provider") or "").lower().replace("_", "-")


def _group_format(quant_config: dict[str, Any], group: dict[str, Any]) -> str:
    return str(group.get("format") or quant_config.get("format") or "").lower()


def _group_is_mxfp4(quant_config: dict[str, Any], group: dict[str, Any]) -> bool:
    fmt = _group_format(quant_config, group)
    if any(token in fmt for token in _MXFP4_FORMATS):
        return True
    weights = group.get("weights") or {}
    activations = group.get("input_activations") or {}
    return (
        str(weights.get("type") or "").lower() == "float"
        and int(weights.get("num_bits") or 0) == 4
        and str(activations.get("type") or "").lower() == "float"
        and int(activations.get("num_bits") or 0) == 4
    )


def _group_is_mxfp8(quant_config: dict[str, Any], group: dict[str, Any]) -> bool:
    fmt = _group_format(quant_config, group)
    if any(token in fmt for token in _MXFP8_FORMATS):
        return True
    weights = group.get("weights") or {}
    activations = group.get("input_activations") or {}
    return (
        str(weights.get("type") or "").lower() == "float"
        and int(weights.get("num_bits") or 0) == 8
        and str(activations.get("type") or "").lower() == "float"
        and int(activations.get("num_bits") or 0) == 8
    )


def _iter_config_groups(
    quant_config: dict[str, Any],
) -> list[tuple[str, dict[str, Any]]]:
    groups = quant_config.get("config_groups")
    if not isinstance(groups, dict):
        return []
    return [
        (str(name), group)
        for name, group in groups.items()
        if isinstance(group, dict)
    ]


def is_autoround_compressed_tensors_mx(
    quant_dict: dict[str, Any] | None,
) -> bool:
    """True for AutoRound MXFP4/MXFP8 compressed-tensors exports."""
    if not (quant_dict and _is_compressed_tensors(quant_dict)):
        return False
    if _provider_name(quant_dict) != _AUTOROUND_PROVIDER:
        return False
    return any(
        _group_is_mxfp4(quant_dict, group) or _group_is_mxfp8(quant_dict, group)
        for _, group in _iter_config_groups(quant_dict)
    )


def is_fp8_block_quant(quant_dict: dict[str, Any] | None) -> bool:
    """True when the checkpoint is native block-FP8."""
    if not quant_dict:
        return False
    if quant_method_name(quant_dict) != "fp8":
        return False
    return quant_dict.get("weight_block_size") is not None


def convert_fp8_weight_scale_inv(
    target_name: str,
    loaded_weight: "torch.Tensor",
) -> "torch.Tensor":
    """Reciprocate a `weight_scale_inv` tensor into the SGLang runtime scale."""
    if not target_name.endswith("weight_scale_inv"):
        return loaded_weight

    import torch

    if not torch.is_floating_point(loaded_weight):
        raise TypeError(f"FP8 scale tensor for {target_name} must be floating point")
    if loaded_weight.numel() == 0:
        raise ValueError(f"Invalid empty FP8 scale tensor for {target_name}")
    if not bool(torch.isfinite(loaded_weight).all().item()):
        raise ValueError(f"Invalid non-finite FP8 scale tensor for {target_name}")
    if bool(torch.any(loaded_weight == 0).item()):
        raise ValueError(f"Invalid zero FP8 scale tensor for {target_name}")

    return torch.reciprocal(loaded_weight)


def _identity_preprocessor(
    target_name: str, loaded_weight: "torch.Tensor"
) -> "torch.Tensor":
    return loaded_weight


def get_weight_preprocessor(
    config: Any = None,
    *,
    fp8_scale_inverted: bool = False,
) -> WeightPreprocessor:
    """Return the per-tensor weight transform for a checkpoint's quantization."""
    quant_dict = resolve_quant_config(config)

    if fp8_scale_inverted and is_fp8_block_quant(quant_dict):
        return convert_fp8_weight_scale_inv
    return _identity_preprocessor


def needs_quant_config_normalization(quant_dict: dict[str, Any] | None) -> bool:
    """True when the checkpoint uses stage-local module-name metadata."""
    method = quant_method_name(quant_dict)
    return method == "auto-round" or is_autoround_compressed_tensors_mx(quant_dict)


def _strip_stage_prefix(pattern: str, plain_prefix: str, escaped_prefix: str) -> str:
    """Strip the stage prefix from the start of a regex pattern."""
    if pattern.startswith(escaped_prefix):
        return pattern[len(escaped_prefix) :]
    if pattern.startswith(plain_prefix):
        return pattern[len(plain_prefix) :]
    leading_wildcard_escaped = r".*" + escaped_prefix
    if pattern.startswith(leading_wildcard_escaped):
        # Drop only the prefix part; keep the leading ".*" wildcard so the
        # normalized regex still matches stage-local module names.
        return r".*" + pattern[len(leading_wildcard_escaped) :]
    return pattern


def _normalize_extra_config_keys(
    quant_config: dict[str, Any], stage_prefix: str
) -> bool:
    """Strip `stage_prefix` from the leading edge of every regex key."""
    extra_config = quant_config.get("extra_config")
    if not (isinstance(extra_config, dict) and extra_config):
        return False

    escaped_prefix = stage_prefix.replace(".", r"\.")
    normalized_extra: dict[str, Any] = {}
    changed = False
    for key, value in extra_config.items():
        normalized_key = _strip_stage_prefix(key, stage_prefix, escaped_prefix)
        changed = changed or normalized_key != key
        normalized_extra[normalized_key] = value

    if not changed:
        return False

    quant_config["extra_config"] = normalized_extra
    return True


def _normalize_block_name_to_quantize(
    quant_config: dict[str, Any], stage_prefix: str
) -> bool:
    """Strip `stage_prefix` from every entry of `block_name_to_quantize`."""
    blocks = quant_config.get("block_name_to_quantize")
    if isinstance(blocks, str):
        block_list = [b.strip() for b in blocks.split(",") if b.strip()]
        was_list = False
    elif isinstance(blocks, list):
        block_list = [str(b) for b in blocks]
        was_list = True
    else:
        return False
    if not block_list:
        return False

    normalized_blocks = [
        entry[len(stage_prefix) :] if entry.startswith(stage_prefix) else entry
        for entry in block_list
    ]
    if normalized_blocks == block_list:
        return False

    quant_config["block_name_to_quantize"] = (
        normalized_blocks if was_list else ",".join(normalized_blocks)
    )
    return True


def _normalize_stage_prefixed_list(
    values: Any,
    stage_prefix: str,
) -> tuple[Any, bool]:
    """Strip stage prefixes from string or list metadata values."""
    if isinstance(values, str):
        normalized = _strip_stage_prefix(
            values, stage_prefix, stage_prefix.replace(".", r"\.")
        )
        return normalized, normalized != values
    if not isinstance(values, list):
        return values, False

    escaped_prefix = stage_prefix.replace(".", r"\.")
    normalized_values = [
        _strip_stage_prefix(str(value), stage_prefix, escaped_prefix)
        for value in values
    ]
    return normalized_values, normalized_values != values


def _normalize_compressed_tensors_targets(
    quant_config: dict[str, Any], stage_prefix: str
) -> bool:
    """Strip stage prefixes from compressed-tensors targets and ignore rules."""
    changed = False
    ignore, ignore_changed = _normalize_stage_prefixed_list(
        quant_config.get("ignore"), stage_prefix
    )
    if ignore_changed:
        quant_config["ignore"] = ignore
        changed = True

    for _, group in _iter_config_groups(quant_config):
        targets, targets_changed = _normalize_stage_prefixed_list(
            group.get("targets"), stage_prefix
        )
        if targets_changed:
            group["targets"] = targets
            changed = True
    return changed


def _load_writable_quant_config(
    hf_config: Any,
) -> tuple[Any, str, dict[str, Any], bool] | None:
    """Return `(owner, metadata_key, quant_config, needs_writeback)` for the
    quant metadata discovered on `hf_config` or a nested stage sub-config,
    or `None` if none is found."""
    visited: set[int] = set()

    def _search(node: Any) -> tuple[Any, str, dict[str, Any], bool] | None:
        if node is None or id(node) in visited:
            return None
        visited.add(id(node))

        for metadata_key in _QUANT_METADATA_KEYS:
            quant_config_raw = _read_metadata(node, metadata_key)
            if quant_config_raw is None:
                continue

            quant_config = _to_mutable_dict(quant_config_raw, metadata_key)
            # If we created a new dict from a non-dict object, we must write it
            # back after mutation so downstream consumers see the normalized names.
            needs_writeback = quant_config is not quant_config_raw
            return node, metadata_key, quant_config, needs_writeback

        for attr in _NESTED_QUANT_CONFIG_ATTRS:
            found = _search(_read_metadata(node, attr))
            if found is not None:
                return found
        return None

    return _search(hf_config)


def _resolve_stage_prefix(hf_config: Any) -> str | None:
    """Return the checkpoint prefix for the active stage architecture."""
    architectures = getattr(hf_config, "architectures", None) or []
    if not architectures:
        return None
    return _STAGE_PREFIX_BY_ARCH.get(architectures[0])


def normalize_quant_config(model_config: Any) -> None:
    """Strip the active stage's checkpoint prefix from the quant config"""
    hf_config = getattr(model_config, "hf_config", None)
    if hf_config is None:
        return

    loaded = _load_writable_quant_config(hf_config)
    if loaded is None:
        return
    owner, metadata_key, quant_config, needs_writeback = loaded

    stage_prefix = _resolve_stage_prefix(hf_config)
    if not stage_prefix:
        return

    blocks_changed = _normalize_block_name_to_quantize(quant_config, stage_prefix)
    extra_changed = _normalize_extra_config_keys(quant_config, stage_prefix)
    compressed_changed = _normalize_compressed_tensors_targets(
        quant_config, stage_prefix
    )
    if not (blocks_changed or extra_changed or compressed_changed):
        return

    if needs_writeback:
        setattr(owner, metadata_key, quant_config)


def _current_cuda_capability() -> int | None:
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        major, minor = torch.cuda.get_device_capability()
        return major * 10 + minor
    except Exception:
        return None


def _resolve_architecture(hf_config: Any) -> str | None:
    architectures = getattr(hf_config, "architectures", None) or []
    return architectures[0] if architectures else None


def _targets_are_moe_only(targets: Any) -> bool:
    if isinstance(targets, str):
        target_list = [targets]
    elif isinstance(targets, list):
        target_list = [str(target) for target in targets]
    else:
        return False
    if not target_list:
        return False
    for target in target_list:
        lowered = target.lower()
        if (
            "experts" not in lowered
            and "routedexperts" not in lowered
            and "fusedmoe" not in lowered
            and "deepepmoe" not in lowered
        ):
            return False
    return True


def _has_speech_stages(hf_config: Any) -> bool:
    return any(
        getattr(hf_config, attr, None) is not None
        for attr in ("talker_config", "code2wav_config")
    )


def _speech_stages_are_ignored(quant_config: dict[str, Any]) -> bool:
    ignore = quant_config.get("ignore") or []
    if isinstance(ignore, str):
        ignore_list = [ignore]
    elif isinstance(ignore, list):
        ignore_list = [str(item) for item in ignore]
    else:
        return False
    ignored = {item.replace(r"\.", ".").lower() for item in ignore_list}
    return any("talker" in item for item in ignored) and any(
        "code2wav" in item for item in ignored
    )


def _validate_mx_hardware(*, needs_mxfp4: bool, needs_mxfp8: bool) -> None:
    capability = _current_cuda_capability()
    if capability is None:
        return
    if needs_mxfp8 and capability not in (100, 120):
        raise ValueError(
            "AutoRound MXFP8 Qwen3-Omni checkpoints require Blackwell "
            "SM100/SM120 CUDA execution. Hopper SM90 and other NVIDIA targets "
            "are not supported by the pinned SGLang MXFP8 path."
        )
    if needs_mxfp4 and capability not in (90, 100, 120):
        raise ValueError(
            "AutoRound MXFP4 Qwen3-Omni checkpoints are supported only for "
            "Thinker MoE experts on NVIDIA SM90/SM100/SM120 CUDA targets."
        )


def validate_quant_config(model_config: Any) -> None:
    """Fail fast on unsupported Qwen3-Omni AutoRound MX combinations."""
    hf_config = getattr(model_config, "hf_config", None)
    if hf_config is None:
        return
    quant_config = resolve_quant_config(hf_config)
    if not is_autoround_compressed_tensors_mx(quant_config):
        return

    arch = _resolve_architecture(hf_config)
    if arch in _OMNI_TALKER_ARCHES:
        raise ValueError(
            "AutoRound MXFP Qwen3-Omni checkpoints may quantize the Thinker "
            "only. Quantized talker/code2wav weights are unsupported; export "
            "those stages in BF16."
        )
    if arch not in _OMNI_THINKER_ARCHES:
        return
    if _has_speech_stages(hf_config) and not _speech_stages_are_ignored(quant_config):
        raise ValueError(
            "AutoRound MXFP Qwen3-Omni checkpoints must keep talker/code2wav "
            "BF16. Add talker and code2wav to the compressed-tensors ignore "
            "list or export a thinker-only checkpoint."
        )

    needs_mxfp4 = False
    needs_mxfp8 = False
    assert quant_config is not None
    for group_name, group in _iter_config_groups(quant_config):
        if _group_is_mxfp4(quant_config, group):
            needs_mxfp4 = True
            if not _targets_are_moe_only(group.get("targets")):
                raise ValueError(
                    "AutoRound MXFP4 Qwen3-Omni support is limited to Thinker "
                    f"MoE experts, but compressed-tensors group {group_name!r} "
                    f"targets {group.get('targets')!r}. Dense and attention "
                    "MXFP4 layers must be exported as BF16 or MXFP8."
                )
        elif _group_is_mxfp8(quant_config, group):
            needs_mxfp8 = True

    _validate_mx_hardware(needs_mxfp4=needs_mxfp4, needs_mxfp8=needs_mxfp8)

    global _MXFP4_A4_NORMALIZATION_LOGGED
    if needs_mxfp4 and not _MXFP4_A4_NORMALIZATION_LOGGED:
        _MXFP4_A4_NORMALIZATION_LOGGED = True
        import logging

        logging.getLogger(__name__).warning(
            "AutoRound MXFP4 exports carry W4A4 metadata, but current CUDA "
            "SGLang execution does not preserve A4 activations: SM90 uses "
            "W4A16-style MoE, SM100 default uses W4A8-style MoE, and SM120 "
            "requires separate validation."
        )
