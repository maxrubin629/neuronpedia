import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np


MODULE_PATH = (
    Path(__file__).resolve().parents[2]
    / "neuronpedia_inference"
    / "mlx_runtime.py"
)


def load_mlx_runtime_module():
    fake_torch = types.ModuleType("torch")
    fake_torch.Tensor = np.ndarray
    fake_torch.long = np.int64
    fake_torch.tensor = lambda value, dtype=None: np.array(
        value,
        dtype=np.int64 if dtype is np.int64 else np.float32,
    )
    sys.modules["torch"] = fake_torch

    spec = importlib.util.spec_from_file_location("mlx_runtime_under_test", MODULE_PATH)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeMx:
    array = staticmethod(lambda value: np.array(value, dtype=np.float32))
    isfinite = staticmethod(np.isfinite)
    all = staticmethod(np.all)
    minimum = staticmethod(np.minimum)
    sum = staticmethod(np.sum)

    class linalg:
        norm = staticmethod(np.linalg.norm)


def test_apply_mlx_steering_additive():
    module = load_mlx_runtime_module()
    runtime = module.MLXSteerModel("openai/gpt-oss-20b")
    runtime._ensure_loaded = lambda: None
    runtime._require_mlx = lambda: (FakeMx, None, None, None, None, None)

    activations = np.array([[[1.0, 4.0]]], dtype=np.float32)
    features = [
        SimpleNamespace(
            hook="blocks.0.hook_resid_post",
            steering_vector=[1.0, 0.0],
            strength=2.0,
        )
    ]

    updated = runtime.apply_mlx_steering(
        activations=activations,
        hook_name="blocks.0.hook_resid_post",
        features=features,
        strength_multiplier=1.5,
        steer_method="SIMPLE_ADDITIVE",
        normalize_steering=False,
    )

    assert updated.tolist() == [[[4.0, 4.0]]]


def test_public_gpt_oss_alias_maps_to_mlx_checkpoint():
    module = load_mlx_runtime_module()
    runtime = module.MLXSteerModel("openai/gpt-oss-20b")

    assert runtime.model_id == "mlx-community/gpt-oss-20b-MXFP4-Q8"


def test_apply_mlx_steering_projection_methods():
    module = load_mlx_runtime_module()
    runtime = module.MLXSteerModel("openai/gpt-oss-20b")
    runtime._ensure_loaded = lambda: None
    runtime._require_mlx = lambda: (FakeMx, None, None, None, None, None)

    features = [
        SimpleNamespace(
            hook="blocks.0.hook_resid_post",
            steering_vector=[3.0, 0.0],
            strength=2.0,
        )
    ]

    orthogonal = runtime.apply_mlx_steering(
        activations=np.array([[[3.0, 4.0]]], dtype=np.float32),
        hook_name="blocks.0.hook_resid_post",
        features=features,
        strength_multiplier=1.0,
        steer_method="ORTHOGONAL_DECOMP",
        normalize_steering=False,
    )
    capped = runtime.apply_mlx_steering(
        activations=np.array([[[5.0, 1.0]]], dtype=np.float32),
        hook_name="blocks.0.hook_resid_post",
        features=features,
        strength_multiplier=1.0,
        steer_method="PROJECTION_CAP",
        normalize_steering=False,
    )

    assert orthogonal.tolist() == [[[6.0, 4.0]]]
    assert capped.tolist() == [[[2.0, 1.0]]]


def test_patch_gpt_oss_model_applies_hook_between_layers():
    module = load_mlx_runtime_module()
    runtime = module.MLXSteerModel("openai/gpt-oss-20b")

    class FakeLayer:
        def __init__(self, delta):
            self.delta = delta
            self.inputs = []

        def __call__(self, x, mask, cache):
            del mask, cache
            self.inputs.append(x.copy())
            return x + self.delta

    class FakeInnerModel:
        def __init__(self):
            self.ga_idx = 0
            self.swa_idx = 0
            self.window_size = 8
            self.layer_types = ["full_attention", "full_attention"]
            self.layers = [FakeLayer(1.0), FakeLayer(2.0)]

        def embed_tokens(self, inputs):
            return np.array(inputs, dtype=np.float32)

        def norm(self, x):
            return x

        def __call__(self, inputs, cache=None, input_embeddings=None):
            del inputs, cache, input_embeddings
            raise AssertionError("patched call should replace the original call")

    fake_inner_model = FakeInnerModel()
    runtime._mlx_model = SimpleNamespace(
        model=fake_inner_model,
        make_cache=lambda: [None, None],
    )
    runtime._cache_collector = {}
    runtime._active_hooks = {
        "blocks.0.hook_resid_post": [lambda x, hook: x + 5.0],
    }

    fake_gpt_oss_module = SimpleNamespace(
        create_attention_mask=lambda x, cache, window_size=None: None,
    )

    runtime._patch_gpt_oss_model(fake_gpt_oss_module, FakeMx)
    result = fake_inner_model(np.array([[[1.0]]], dtype=np.float32))

    assert result.tolist() == [[[9.0]]]
    assert fake_inner_model.layers[0].inputs[0].tolist() == [[[1.0]]]
    assert fake_inner_model.layers[1].inputs[0].tolist() == [[[7.0]]]
    assert runtime._cache_collector["blocks.0.hook_resid_post"].tolist() == [[[2.0]]]
