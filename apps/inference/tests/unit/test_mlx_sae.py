import importlib.util
import json
import os
import sys
import types
from pathlib import Path

import numpy as np


MODULE_PATH = (
    Path(__file__).resolve().parents[2]
    / "neuronpedia_inference"
    / "mlx_sae.py"
)


class FakeTensor:
    def __init__(self, values):
        self.values = np.array(values, dtype=np.float32)

    def detach(self):
        return self

    def float(self):
        return self

    def cpu(self):
        return self

    @property
    def T(self):
        return FakeTensor(self.values.T)

    def contiguous(self):
        return FakeTensor(np.ascontiguousarray(self.values))

    @property
    def shape(self):
        return self.values.shape

    def tolist(self):
        return self.values.tolist()


def load_mlx_sae_module():
    fake_torch = types.ModuleType("torch")
    fake_torch.Tensor = FakeTensor
    fake_torch.tensor = lambda value, dtype=None: FakeTensor(value)
    fake_torch.matmul = lambda left, right: FakeTensor(np.matmul(left.values, right.values))
    fake_torch.relu = lambda value: FakeTensor(np.maximum(value.values, 0.0))
    sys.modules["torch"] = fake_torch

    spec = importlib.util.spec_from_file_location("mlx_sae_under_test", MODULE_PATH)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_build_mlx_sae_config_discovers_local_snapshot(tmp_path):
    module = load_mlx_sae_module()
    (tmp_path / "resid_post_layer_11" / "trainer_0").mkdir(parents=True)
    (tmp_path / "resid_post_layer_12" / "trainer_1").mkdir(parents=True)
    os.environ["MLX_GPT_OSS_SAE_DIR"] = str(tmp_path)

    config = module.build_mlx_sae_config("openai/gpt-oss-20b")

    assert config == [
        {
            "local": True,
            "model": "openai/gpt-oss-20b",
            "saes": ["11-resid-post-aa"],
            "set": "resid-post-aa",
            "type": "mlx-gpt-oss",
        },
        {
            "local": True,
            "model": "openai/gpt-oss-20b",
            "saes": ["12-resid-post-ab"],
            "set": "resid-post-ab",
            "type": "mlx-gpt-oss",
        },
    ]


def test_build_mlx_sae_config_prefers_manifest_artifacts(tmp_path):
    module = load_mlx_sae_module()
    source_dir = tmp_path / "11-resid-post-aa"
    source_dir.mkdir(parents=True)
    (source_dir / "manifest.json").write_text(
        json.dumps(
            {
                "format": "neuronpedia-mlx-sae-v1",
                "source": "11-resid-post-aa",
                "source_set": "resid-post-aa",
                "hook_name": "blocks.11.hook_resid_post",
                "weights_file": "weights.npz",
            }
        ),
        encoding="utf-8",
    )
    np.savez(
        source_dir / "weights.npz",
        W_enc=np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32),
        W_dec=np.array([[5.0, 6.0], [7.0, 8.0]], dtype=np.float32),
        b_enc=np.array([0.1, 0.2], dtype=np.float32),
        b_dec=np.array([0.3, 0.4], dtype=np.float32),
    )
    os.environ["MLX_GPT_OSS_SAE_DIR"] = str(tmp_path)

    config = module.build_mlx_sae_config("openai/gpt-oss-20b")

    assert config == [
        {
            "local": True,
            "model": "openai/gpt-oss-20b",
            "saes": ["11-resid-post-aa"],
            "set": "resid-post-aa",
            "type": "mlx-gpt-oss",
        }
    ]


def test_load_mlx_sae_converts_checkpoint_shapes(tmp_path, monkeypatch):
    module = load_mlx_sae_module()
    checkpoint_path = tmp_path / "resid_post_layer_11" / "trainer_0" / "ae.pt"
    checkpoint_path.parent.mkdir(parents=True)
    checkpoint_path.write_bytes(b"checkpoint placeholder")
    os.environ["MLX_GPT_OSS_SAE_DIR"] = str(tmp_path)

    monkeypatch.setattr(
        module,
        "_load_state_dict",
        lambda path: {
            "encoder.weight": FakeTensor([[1, 2, 3], [4, 5, 6]]),
            "decoder.weight": FakeTensor([[7, 8], [9, 10], [11, 12]]),
            "encoder.bias": FakeTensor([0.1, 0.2]),
            "bias": FakeTensor([0.3, 0.4, 0.5]),
        },
    )

    sae = module.load_mlx_sae("11-resid-post-aa")

    assert sae.hook_name == "blocks.11.hook_resid_post"
    assert sae.W_enc.shape == (3, 2)
    assert sae.W_dec.shape == (2, 3)
    assert sae.b_enc.shape == (2,)
    assert sae.b_dec.shape == (3,)


def test_load_mlx_sae_reads_manifest_artifact(tmp_path):
    module = load_mlx_sae_module()
    source_dir = tmp_path / "11-resid-post-aa"
    source_dir.mkdir(parents=True)
    (source_dir / "manifest.json").write_text(
        json.dumps(
            {
                "format": "neuronpedia-mlx-sae-v1",
                "source": "11-resid-post-aa",
                "source_set": "resid-post-aa",
                "hook_name": "blocks.11.hook_resid_post",
                "weights_file": "weights.npz",
            }
        ),
        encoding="utf-8",
    )
    np.savez(
        source_dir / "weights.npz",
        W_enc=np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32),
        W_dec=np.array([[5.0, 6.0], [7.0, 8.0]], dtype=np.float32),
        b_enc=np.array([0.1, 0.2], dtype=np.float32),
        b_dec=np.array([0.3, 0.4], dtype=np.float32),
    )
    os.environ["MLX_GPT_OSS_SAE_DIR"] = str(tmp_path)

    sae = module.load_mlx_sae("11-resid-post-aa")

    assert sae.hook_name == "blocks.11.hook_resid_post"
    assert sae.W_enc.shape == (2, 2)
    assert sae.W_dec.shape == (2, 2)
    assert sae.b_enc.tolist() == [0.10000000149011612, 0.20000000298023224]
    assert sae.b_dec.tolist() == [0.30000001192092896, 0.4000000059604645]
