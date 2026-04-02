import json
from pathlib import Path

import numpy as np
import torch
import typer
from huggingface_hub import snapshot_download


# Example: map HF trainer folders to the Neuronpedia source suffixes.
TRAINER_FOLDER_TO_SUFFIX = {
    "trainer_0": "aa",
    "trainer_1": "ab",
}

app = typer.Typer()


def _pick_tensor(state_dict: dict[str, torch.Tensor], names: list[str]) -> torch.Tensor:
    # Example: iterate through the acceptable checkpoint tensor names.
    for name in names:
        # Example: found "encoder.weight" in the raw checkpoint.
        if name in state_dict:
            # Example: detached CPU float tensor ready for numpy export.
            return state_dict[name].detach().float().cpu()
    # Example: fail loudly when the raw checkpoint layout drifts.
    raise KeyError(f"Missing tensor. Tried: {names}")


def _source_id_from_paths(layer_folder_name: str, trainer_folder_name: str) -> str:
    # Example: 15 from "resid_post_layer_15".
    layer_text = layer_folder_name.split("_")[-1]
    # Example: "aa" for "trainer_0".
    trainer_suffix = TRAINER_FOLDER_TO_SUFFIX[trainer_folder_name]
    # Example: "15-resid-post-aa".
    return f"{layer_text}-resid-post-{trainer_suffix}"


def _hook_name_from_source_id(source_id: str) -> str:
    # Example: "15".
    layer_text = source_id.split("-")[0]
    # Example: "blocks.15.hook_resid_post".
    return f"blocks.{layer_text}.hook_resid_post"


def _convert_checkpoint(checkpoint_path: Path, config_path: Path, output_dir: Path) -> None:
    # Example: raw HF checkpoint state dict from "ae.pt".
    state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    # Example: {"activation_dim": 2880, "dict_size": 131072, ...}.
    config = json.loads(config_path.read_text(encoding="utf-8"))
    # Example: "15-resid-post-aa".
    source_id = _source_id_from_paths(checkpoint_path.parent.parent.name, checkpoint_path.parent.name)
    # Example shape before transpose: [dict_size, activation_dim].
    encoder_weight = _pick_tensor(state_dict, ["encoder.weight", "W_enc"])
    # Example shape before transpose: [activation_dim, dict_size].
    decoder_weight = _pick_tensor(state_dict, ["decoder.weight", "W_dec"])
    # Example shape: [dict_size].
    encoder_bias = _pick_tensor(state_dict, ["encoder.bias", "b_enc", "gate_bias"])
    # Example shape: [activation_dim].
    decoder_bias = _pick_tensor(state_dict, ["bias", "decoder_bias", "b_dec"])

    # Example: "/.../converted/15-resid-post-aa".
    source_output_dir = output_dir / source_id
    # Example: ensure the artifact directory exists before writing files.
    source_output_dir.mkdir(parents=True, exist_ok=True)
    # Example: runtime-shaped encoder weights [activation_dim, dict_size].
    w_enc = encoder_weight.T.contiguous().numpy().astype(np.float32, copy=False)
    # Example: runtime-shaped decoder weights [dict_size, activation_dim].
    w_dec = decoder_weight.T.contiguous().numpy().astype(np.float32, copy=False)
    # Example: runtime-shaped encoder bias [dict_size].
    b_enc = encoder_bias.contiguous().numpy().astype(np.float32, copy=False)
    # Example: runtime-shaped decoder bias [activation_dim].
    b_dec = decoder_bias.contiguous().numpy().astype(np.float32, copy=False)
    # Example: compressed numpy archive path.
    weights_path = source_output_dir / "weights.npz"
    # Example: persist the tensors in the format the MLX runtime loader expects.
    np.savez_compressed(weights_path, W_enc=w_enc, W_dec=w_dec, b_enc=b_enc, b_dec=b_dec)

    # Example: small manifest that captures the Neuronpedia source mapping.
    manifest = {
        "format": "neuronpedia-mlx-sae-v1",
        "model_id": config.get("lm_name", "openai/gpt-oss-20b"),
        "source": source_id,
        "source_set": "-".join(source_id.split("-")[1:]),
        "layer": config.get("layer"),
        "activation_dim": config.get("activation_dim"),
        "dictionary_size": config.get("dict_size"),
        "hook_name": _hook_name_from_source_id(source_id),
        "weights_file": weights_path.name,
        "raw_checkpoint_path": str(checkpoint_path),
        "raw_config_path": str(config_path),
    }
    # Example: manifest written next to the converted weights.
    (source_output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )


@app.command()
def main(
    output_dir: str = typer.Option(
        ...,
        "--output-dir",
        help="Directory where converted source-id folders should be written.",
    ),
    input_dir: str | None = typer.Option(
        None,
        "--input-dir",
        help="Optional local HF snapshot root. If omitted, the script downloads the repo snapshot.",
    ),
    hf_repo_id: str = typer.Option(
        "andyrdt/saes-gpt-oss-20b",
        "--hf-repo-id",
        help="Hugging Face repo to download when --input-dir is omitted.",
    ),
    source_ids: list[str] = typer.Option(
        [],
        "--source-id",
        help="Optional repeated source ids to convert, like --source-id 15-resid-post-aa.",
    ),
) -> None:
    # Example: local output directory for converted SAE artifacts.
    output_root = Path(output_dir).expanduser().resolve()
    # Example: ensure the output root exists before writing converted files.
    output_root.mkdir(parents=True, exist_ok=True)
    # Example: local HF snapshot root, either caller-provided or freshly downloaded.
    input_root = (
        Path(input_dir).expanduser().resolve()
        if input_dir
        else Path(
            snapshot_download(
                repo_id=hf_repo_id,
                allow_patterns=[
                    "resid_post_layer_*/trainer_*/ae.pt",
                    "resid_post_layer_*/trainer_*/config.json",
                ],
            )
        )
    )
    # Example: optional filter set like {"15-resid-post-aa"}.
    allowed_source_ids = set(source_ids)

    # Example: one raw checkpoint converted at a time.
    for checkpoint_path in sorted(input_root.glob("resid_post_layer_*/trainer_*/ae.pt")):
        # Example: "/.../resid_post_layer_15/trainer_0/config.json".
        config_path = checkpoint_path.with_name("config.json")
        # Example: skip incomplete local snapshots.
        if not config_path.exists():
            continue
        # Example: "15-resid-post-aa".
        source_id = _source_id_from_paths(checkpoint_path.parent.parent.name, checkpoint_path.parent.name)
        # Example: skip sources outside the caller's allow-list.
        if allowed_source_ids and source_id not in allowed_source_ids:
            continue
        # Example: convert one raw checkpoint into manifest + weights.npz.
        _convert_checkpoint(checkpoint_path, config_path, output_root)
        # Example: operator-facing progress line for the converted source.
        typer.echo(f"Converted {source_id}")


if __name__ == "__main__":
    app()
