import json
from pathlib import Path
from urllib.request import urlopen

import typer


# Example: stable public source ids that exist in the public dataset export today.
PUBLIC_SOURCE_IDS = [
    "3-resid-post-aa",
    "7-resid-post-aa",
    "11-resid-post-aa",
    "15-resid-post-aa",
    "19-resid-post-aa",
    "23-resid-post-aa",
]

# Example: public S3 metadata base for gpt-oss-20b.
PUBLIC_DATASET_BASE_URL = "https://neuronpedia-datasets.s3.amazonaws.com/v1/gpt-oss-20b"

# Example: canonical Neuronpedia model id.
MODEL_ID = "gpt-oss-20b"

# Example: canonical gpt-oss release source-set id.
SOURCE_SET_NAME = "resid-post-aa"

# Example: localhost inference host row id.
LOCAL_INFERENCE_HOST_ID = "localhost-gpt-oss-20b"

app = typer.Typer()


def _read_jsonl(path: Path) -> list[dict]:
    # Example: [] when the metadata file does not exist yet.
    if not path.exists():
        return []
    # Example: one parsed JSON row per line.
    with path.open("r", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def _download_jsonl(url: str) -> list[dict]:
    # Example: raw bytes from the public dataset bucket.
    with urlopen(url) as response:
        # Example: decoded JSONL body.
        body = response.read().decode("utf-8")
    # Example: one parsed JSON row per line.
    return [json.loads(line) for line in body.splitlines() if line.strip()]


def _load_or_download_jsonl(path: Path, url: str, fetch_missing_metadata: bool) -> list[dict]:
    # Example: already-present local metadata rows.
    existing_rows = _read_jsonl(path)
    # Example: fast path when the file already exists.
    if existing_rows:
        return existing_rows
    # Example: fail early when the caller requested a pure in-place patch.
    if not fetch_missing_metadata:
        raise FileNotFoundError(f"Missing metadata file: {path}")
    # Example: public metadata rows downloaded from S3.
    return _download_jsonl(url)


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    # Example: ensure the source directory exists before writing.
    path.parent.mkdir(parents=True, exist_ok=True)
    # Example: JSONL output file for Neuronpedia import.
    with path.open("w", encoding="utf-8") as file:
        # Example: one JSON row per line.
        for row in rows:
            file.write(json.dumps(row) + "\n")


def _default_source_id(source_ids: list[str]) -> str:
    # Example: ["3-resid-post-aa", "7-resid-post-aa"].
    sorted_source_ids = sorted(source_ids, key=lambda source_id: int(source_id.split("-")[0]))
    # Example: "3-resid-post-aa".
    return sorted_source_ids[0]


@app.command()
def main(
    dataset_root: str = typer.Option(
        ...,
        "--dataset-root",
        help="Local gpt-oss-20b dataset directory that contains one folder per source id.",
    ),
    host_url: str = typer.Option(
        "http://127.0.0.1:5002",
        "--host-url",
        help="Inference host URL to write into inference_hosts.jsonl.",
    ),
    fetch_missing_metadata: bool = typer.Option(
        True,
        "--fetch-missing-metadata/--no-fetch-missing-metadata",
        help="Download model/source/release metadata from the public dataset when local files are missing.",
    ),
    source_ids: list[str] = typer.Option(
        [],
        "--source-id",
        help="Optional repeated source ids to patch, like --source-id 15-resid-post-aa.",
    ),
) -> None:
    # Example: "/Users/max/data/gpt-oss-20b".
    dataset_root_path = Path(dataset_root).expanduser().resolve()
    # Example: ensure the dataset root exists before patching metadata in place.
    dataset_root_path.mkdir(parents=True, exist_ok=True)
    # Example: ["3-resid-post-aa", ..., "23-resid-post-aa"].
    source_ids_to_patch = source_ids or PUBLIC_SOURCE_IDS.copy()
    # Example: "3-resid-post-aa".
    default_source_id = _default_source_id(source_ids_to_patch)

    # Example: one source directory patched at a time.
    for source_id in source_ids_to_patch:
        # Example: "/Users/max/data/gpt-oss-20b/15-resid-post-aa".
        source_dir = dataset_root_path / source_id
        # Example: source-specific public metadata base URL.
        source_base_url = f"{PUBLIC_DATASET_BASE_URL}/{source_id}"

        # Example: [{"id": "gpt-oss-20b", ...}].
        model_rows = _load_or_download_jsonl(
            source_dir / "model.jsonl",
            f"{source_base_url}/model.jsonl",
            fetch_missing_metadata,
        )
        # Example: [{"name": "resid-post-aa", ...}].
        source_set_rows = _load_or_download_jsonl(
            source_dir / "sourceset.jsonl",
            f"{source_base_url}/sourceset.jsonl",
            fetch_missing_metadata,
        )
        # Example: [{"id": "15-resid-post-aa", ...}].
        source_rows = _load_or_download_jsonl(
            source_dir / "source.jsonl",
            f"{source_base_url}/source.jsonl",
            fetch_missing_metadata,
        )
        # Example: [{"name": "gpt-oss-sae", ...}].
        release_rows = _load_or_download_jsonl(
            source_dir / "release.jsonl",
            f"{source_base_url}/release.jsonl",
            fetch_missing_metadata,
        )

        # Example: patched model row with inference search enabled.
        patched_model_rows = [
            {
                **row,
                "inferenceEnabled": True,
                "defaultSourceSetName": SOURCE_SET_NAME,
                "defaultSourceId": default_source_id,
            }
            for row in model_rows
        ]
        # Example: patched release row with a stable default source.
        patched_release_rows = [
            {
                **row,
                "defaultSourceSetName": SOURCE_SET_NAME,
                "defaultSourceId": default_source_id,
            }
            for row in release_rows
        ]
        # Example: patched source-set row with inference search enabled.
        patched_source_set_rows = [
            {
                **row,
                "hasDashboards": True,
                "allowInferenceSearch": True,
            }
            for row in source_set_rows
        ]
        # Example: patched source row for one real public gpt-oss source.
        patched_source_rows = [
            {
                **row,
                "inferenceEnabled": True,
                "hasDashboards": True,
            }
            for row in source_rows
        ]
        # Example: one localhost inference-host record for this model.
        inference_host_rows = [
            {
                "id": LOCAL_INFERENCE_HOST_ID,
                "name": "Local gpt-oss-20b MLX",
                "hostUrl": host_url,
                "engine": "TRANSFORMER_LENS",
                "modelId": MODEL_ID,
            }
        ]
        # Example: one join row that maps this imported source to the local host.
        inference_host_source_rows = [
            {
                "sourceId": source_id,
                "sourceModelId": MODEL_ID,
                "inferenceHostId": LOCAL_INFERENCE_HOST_ID,
            }
        ]

        # Example: model.jsonl rewritten in place with fixed defaults.
        _write_jsonl(source_dir / "model.jsonl", patched_model_rows)
        # Example: release.jsonl rewritten in place with fixed defaults.
        _write_jsonl(source_dir / "release.jsonl", patched_release_rows)
        # Example: sourceset.jsonl rewritten in place with inference search enabled.
        _write_jsonl(source_dir / "sourceset.jsonl", patched_source_set_rows)
        # Example: source.jsonl rewritten in place with inference enabled.
        _write_jsonl(source_dir / "source.jsonl", patched_source_rows)
        # Example: synthetic localhost inference-host metadata for Neuronpedia import.
        _write_jsonl(source_dir / "inference_hosts.jsonl", inference_host_rows)
        # Example: synthetic localhost source-to-host mapping metadata for Neuronpedia import.
        _write_jsonl(
            source_dir / "inference_hosts_on_source.jsonl",
            inference_host_source_rows,
        )

        # Example: operator-facing confirmation for this patched source directory.
        typer.echo(f"Patched {source_id} in {source_dir}")


if __name__ == "__main__":
    app()
