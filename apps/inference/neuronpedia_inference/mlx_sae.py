import json
import logging
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch


# Example: module-level logger for SAE discovery and loading.
logger = logging.getLogger(__name__)

# Example: Neuronpedia source suffix for the first trainer shard.
TRAINER_SUFFIX_TO_FOLDER = {
    "aa": "trainer_0",
    "ab": "trainer_1",
}

# Example: Reverse lookup when scanning an on-disk HF snapshot.
FOLDER_TO_TRAINER_SUFFIX = {
    folder: suffix for suffix, folder in TRAINER_SUFFIX_TO_FOLDER.items()
}

# Example: converted artifact manifest filename.
MANIFEST_FILE_NAME = "manifest.json"

# Example: converted artifact weights filename.
WEIGHTS_FILE_NAME = "weights.npz"


class MlxSae:
    def __init__(
        self,
        source: str,
        hook_name: str,
        w_enc: torch.Tensor,
        w_dec: torch.Tensor,
        b_enc: torch.Tensor,
        b_dec: torch.Tensor,
    ) -> None:
        # Example: "11-resid-post-aa".
        self.source = source
        # Example: "blocks.11.hook_resid_post".
        self.hook_name = hook_name
        # Example shape: [2880, 131072].
        self.W_enc = w_enc
        # Example shape: [131072, 2880].
        self.W_dec = w_dec
        # Example shape: [131072].
        self.b_enc = b_enc
        # Example shape: [2880].
        self.b_dec = b_dec
        # Example: object with the attributes older endpoints already expect.
        self.cfg = SimpleNamespace(
            metadata=SimpleNamespace(
                hook_name=hook_name,
                neuronpedia_id=source,
                prepend_bos=False,
            )
        )

    def encode(self, activation_data: torch.Tensor) -> torch.Tensor:
        # Example shape: [batch, 2880].
        centered = activation_data - self.b_dec
        # Example shape: [batch, 131072].
        encoded = torch.matmul(centered, self.W_enc) + self.b_enc
        # Example shape: [batch, 131072].
        return torch.relu(encoded)


def is_mlx_sae_model(model_id: str) -> bool:
    # Example: "gpt-oss-20b" or "openai/gpt-oss-20b".
    normalized_model_id = model_id.lower()
    # Example: True for every gpt-oss alias we support in wave 1.
    return "gpt-oss-20b" in normalized_model_id


def get_mlx_sae_root() -> Path | None:
    # Example: "/Users/max/.cache/hf/andyrdt/saes-gpt-oss-20b".
    root_value = os.getenv("MLX_GPT_OSS_SAE_DIR")
    # Example: no local snapshot configured yet.
    if not root_value:
        return None
    # Example: normalized filesystem path object.
    root_path = Path(root_value).expanduser()
    # Example: None when the configured directory does not exist.
    if not root_path.exists():
        return None
    # Example: ready-to-scan SAE snapshot root.
    return root_path


def _folder_name_for_source(source: str) -> tuple[str, str]:
    # Example: ["11", "resid", "post", "aa"].
    source_parts = source.split("-")
    # Example: reject unsupported source naming early.
    if len(source_parts) != 4:
        raise ValueError(f"Unsupported MLX SAE source: {source}")
    # Example: "11".
    layer_text = source_parts[0]
    # Example: "aa".
    trainer_suffix = source_parts[-1]
    # Example: "resid_post_layer_11".
    layer_folder = f"resid_post_layer_{layer_text}"
    # Example: "trainer_0".
    trainer_folder = TRAINER_SUFFIX_TO_FOLDER.get(trainer_suffix, "")
    # Example: reject unknown trainer suffixes instead of guessing.
    if not trainer_folder:
        raise ValueError(f"Unsupported MLX SAE trainer suffix: {trainer_suffix}")
    # Example: ("resid_post_layer_11", "trainer_0").
    return layer_folder, trainer_folder


def _hook_name_for_source(source: str) -> str:
    # Example: 11 from "11-resid-post-aa".
    layer_index = int(source.split("-")[0])
    # Example: "blocks.11.hook_resid_post".
    return f"blocks.{layer_index}.hook_resid_post"


def _load_state_dict(path: Path) -> dict[str, torch.Tensor]:
    # Example: torch-loaded state dict from "ae.pt".
    state_dict = torch.load(path, map_location="cpu", weights_only=False)
    # Example: return the nested dictionary as-is.
    return state_dict


def _load_manifest(path: Path) -> dict[str, str | int]:
    # Example: {"source": "11-resid-post-aa", ...}.
    with path.open("r", encoding="utf-8") as manifest_file:
        # Example: parsed JSON manifest.
        manifest = json.load(manifest_file)
    # Example: manifest dictionary ready for downstream field access.
    return manifest


def _list_manifest_paths(sae_root: Path) -> list[Path]:
    # Example: ["/.../11-resid-post-aa/manifest.json", ...].
    manifest_paths = sorted(sae_root.rglob(MANIFEST_FILE_NAME))
    # Example: only real files, not dangling matches.
    return [manifest_path for manifest_path in manifest_paths if manifest_path.is_file()]


def _find_manifest_path_for_source(sae_root: Path, source: str) -> Path | None:
    # Example: "/.../11-resid-post-aa/manifest.json".
    direct_manifest_path = sae_root / source / MANIFEST_FILE_NAME
    # Example: fast-path when the converted artifact uses one folder per source id.
    if direct_manifest_path.exists():
        return direct_manifest_path
    # Example: fallback scan across every manifest in the converted artifact root.
    for manifest_path in _list_manifest_paths(sae_root):
        # Example: {"source": "11-resid-post-aa"}.
        manifest = _load_manifest(manifest_path)
        # Example: match the exact Neuronpedia source id.
        if manifest.get("source") == source:
            return manifest_path
    # Example: no converted manifest for this source.
    return None


def _torch_tensor_from_numpy(values: np.ndarray) -> torch.Tensor:
    # Example shape: [2880, 131072].
    float_values = values.astype(np.float32, copy=False)
    # Example: torch.float32 in real runtime, or None in lightweight unit tests.
    tensor_dtype = getattr(torch, "float32", None)
    # Example: torch tensor created from nested Python lists for broad compatibility.
    return torch.tensor(float_values.tolist(), dtype=tensor_dtype)


def _load_manifest_tensors(
    manifest_path: Path,
) -> tuple[dict[str, str | int], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    # Example: {"weights_file": "weights.npz"}.
    manifest = _load_manifest(manifest_path)
    # Example: "/.../11-resid-post-aa/weights.npz".
    weights_path = manifest_path.parent / str(manifest.get("weights_file", WEIGHTS_FILE_NAME))
    # Example: fail clearly when the converted artifact is incomplete.
    if not weights_path.exists():
        raise FileNotFoundError(f"Missing MLX SAE weights: {weights_path}")
    # Example: lazily loaded numpy archive.
    archive = np.load(weights_path)
    # Example shape: [2880, 131072].
    w_enc = _torch_tensor_from_numpy(archive["W_enc"])
    # Example shape: [131072, 2880].
    w_dec = _torch_tensor_from_numpy(archive["W_dec"])
    # Example shape: [131072].
    b_enc = _torch_tensor_from_numpy(archive["b_enc"])
    # Example shape: [2880].
    b_dec = _torch_tensor_from_numpy(archive["b_dec"])
    # Example: fully loaded manifest and tensors.
    return manifest, w_enc, w_dec, b_enc, b_dec


def _pick_tensor(
    state_dict: dict[str, torch.Tensor],
    candidate_names: list[str],
) -> torch.Tensor:
    # Example: first matching tensor among multiple checkpoint naming schemes.
    for candidate_name in candidate_names:
        # Example: true for "encoder.weight".
        if candidate_name in state_dict:
            # Example shape depends on the current tensor family.
            return state_dict[candidate_name].detach().float().cpu()
    # Example: fail loudly when checkpoint layout drifts.
    raise KeyError(f"Missing tensor. Tried: {candidate_names}")


def load_mlx_sae(source: str) -> MlxSae:
    # Example: "/Users/max/.cache/.../saes-gpt-oss-20b".
    sae_root = get_mlx_sae_root()
    # Example: reject missing local checkpoint roots with a clear error.
    if sae_root is None:
        raise ValueError("MLX_GPT_OSS_SAE_DIR must point to a local gpt-oss SAE snapshot")
    # Example: "/.../11-resid-post-aa/manifest.json" when converted artifacts are available.
    manifest_path = _find_manifest_path_for_source(sae_root, source)
    # Example: prefer converted manifest artifacts over raw training checkpoints.
    if manifest_path is not None:
        # Example: manifest plus runtime-shaped tensors.
        manifest, w_enc, w_dec, b_enc, b_dec = _load_manifest_tensors(manifest_path)
        # Example: "blocks.11.hook_resid_post".
        hook_name = str(manifest.get("hook_name", _hook_name_for_source(source)))
        # Example: torch-backed SAE object that matches the old endpoint contract.
        sae = MlxSae(
            source=source,
            hook_name=hook_name,
            w_enc=w_enc.contiguous(),
            w_dec=w_dec.contiguous(),
            b_enc=b_enc.contiguous(),
            b_dec=b_dec.contiguous(),
        )
        # Example: info log with the exact converted artifact source.
        logger.info("Loaded MLX SAE %s from %s", source, manifest_path)
        # Example: ready-to-use converted SAE instance.
        return sae
    # Example: ("resid_post_layer_11", "trainer_0").
    layer_folder, trainer_folder = _folder_name_for_source(source)
    # Example: "/.../resid_post_layer_11/trainer_0/ae.pt".
    checkpoint_path = sae_root / layer_folder / trainer_folder / "ae.pt"
    # Example: guard against incomplete local snapshots.
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Missing MLX SAE checkpoint: {checkpoint_path}")
    # Example: raw state dict from Andy Arditi's checkpoint.
    state_dict = _load_state_dict(checkpoint_path)
    # Example shape before transpose: [dict_size, activation_dim].
    encoder_weight = _pick_tensor(state_dict, ["encoder.weight", "W_enc"])
    # Example shape before transpose: [activation_dim, dict_size].
    decoder_weight = _pick_tensor(state_dict, ["decoder.weight", "W_dec"])
    # Example shape: [dict_size].
    encoder_bias = _pick_tensor(state_dict, ["encoder.bias", "b_enc", "gate_bias"])
    # Example shape: [activation_dim].
    decoder_bias = _pick_tensor(
        state_dict,
        ["bias", "decoder_bias", "b_dec"],
    )
    # Example shape after transpose: [activation_dim, dict_size].
    w_enc = encoder_weight.T.contiguous()
    # Example shape after transpose: [dict_size, activation_dim].
    w_dec = decoder_weight.T.contiguous()
    # Example: "blocks.11.hook_resid_post".
    hook_name = _hook_name_for_source(source)
    # Example: torch-backed SAE object that matches the old endpoint contract.
    sae = MlxSae(
        source=source,
        hook_name=hook_name,
        w_enc=w_enc,
        w_dec=w_dec,
        b_enc=encoder_bias.contiguous(),
        b_dec=decoder_bias.contiguous(),
    )
    # Example: info log with the exact checkpoint source.
    logger.info("Loaded MLX SAE %s from %s", source, checkpoint_path)
    # Example: ready-to-use SAE instance.
    return sae


def build_mlx_sae_config(model_id: str) -> list[dict[str, str | list[str]]]:
    # Example: [] for every non-gpt-oss model.
    if not is_mlx_sae_model(model_id):
        return []
    # Example: [] until the local checkpoint root exists.
    sae_root = get_mlx_sae_root()
    # Example: no local MLX SAE config when nothing is on disk yet.
    if sae_root is None:
        return []
    # Example: {"resid-post-aa": ["3-resid-post-aa", ...]} from converted manifests.
    manifest_grouped_sources: dict[str, list[str]] = {}
    # Example: each converted artifact manifest on disk.
    for manifest_path in _list_manifest_paths(sae_root):
        # Example: {"source": "11-resid-post-aa", "source_set": "resid-post-aa"}.
        manifest = _load_manifest(manifest_path)
        # Example: "11-resid-post-aa".
        source_name = str(manifest.get("source", ""))
        # Example: skip malformed manifests instead of crashing startup.
        if source_name == "":
            continue
        # Example: "resid-post-aa".
        set_name = str(
            manifest.get(
                "source_set",
                "-".join(source_name.split("-")[1:]),
            )
        )
        # Example: initialize the grouped set lazily.
        manifest_grouped_sources.setdefault(set_name, [])
        # Example: append one Neuronpedia source id from the converted artifact.
        manifest_grouped_sources[set_name].append(source_name)
    # Example: prefer explicit converted manifests when they exist.
    if manifest_grouped_sources:
        return [
            {
                "model": model_id,
                "set": set_name,
                "type": "mlx-gpt-oss",
                "local": True,
                "saes": sorted(source_names),
            }
            for set_name, source_names in sorted(manifest_grouped_sources.items())
        ]
    # Example: {"resid-post-aa": ["3-resid-post-aa", ...]}.
    grouped_sources: dict[str, list[str]] = {}
    # Example: each item like "/.../resid_post_layer_11".
    for layer_folder in sorted(sae_root.glob("resid_post_layer_*")):
        # Example: skip non-directories inside the snapshot.
        if not layer_folder.is_dir():
            continue
        # Example: 11 extracted from "resid_post_layer_11".
        layer_text = layer_folder.name.split("_")[-1]
        # Example: each item like "/.../resid_post_layer_11/trainer_0".
        for trainer_folder in sorted(layer_folder.glob("trainer_*")):
            # Example: "aa" for "trainer_0".
            trainer_suffix = FOLDER_TO_TRAINER_SUFFIX.get(trainer_folder.name)
            # Example: skip trainers we do not map yet.
            if trainer_suffix is None:
                continue
            # Example: "resid-post-aa".
            set_name = f"resid-post-{trainer_suffix}"
            # Example: "11-resid-post-aa".
            source_name = f"{layer_text}-resid-post-{trainer_suffix}"
            # Example: initialize the grouped set lazily.
            grouped_sources.setdefault(set_name, [])
            # Example: append one Neuronpedia source id.
            grouped_sources[set_name].append(source_name)
    # Example: flattened config rows that match Config.sae_config.
    return [
        {
            "model": model_id,
            "set": set_name,
            "type": "mlx-gpt-oss",
            "local": True,
            "saes": sorted(source_names),
        }
        for set_name, source_names in sorted(grouped_sources.items())
    ]
