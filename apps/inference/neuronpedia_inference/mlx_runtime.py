import contextlib
import logging
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Callable

import torch


# Example: module-level logger for load and generation events.
logger = logging.getLogger(__name__)

# Example: user-facing gpt-oss aliases that Neuronpedia sends over the wire.
GPT_OSS_MODEL_ALIASES = {
    "gpt-oss-20b",
    "openai/gpt-oss-20b",
    "mlx-community/gpt-oss-20b-mxfp4-q4",
}

# Example: MLX-native quantized checkpoint that runs on Apple Silicon.
DEFAULT_MLX_GPT_OSS_MODEL_ID = "mlx-community/gpt-oss-20b-MXFP4-Q8"


@dataclass
class _HookRef:
    # Example: "blocks.11.hook_resid_post".
    name: str


class _HookContext:
    def __init__(self, model: "MLXSteerModel", fwd_hooks: list[tuple[str, Callable]]):
        # Example: wrapper around one MLX-backed model instance.
        self.model = model
        # Example: [("blocks.11.hook_resid_post", steering_hook)].
        self.fwd_hooks = fwd_hooks

    def __enter__(self) -> None:
        # Example: start a request-local hook scope.
        self.model._active_hooks = {}
        # Example: register every hook function under its hook name.
        for hook_name, hook_fn in self.fwd_hooks:
            # Example: {"blocks.11.hook_resid_post": [fn]}.
            self.model._active_hooks.setdefault(hook_name, [])
            # Example: append one forward hook callback.
            self.model._active_hooks[hook_name].append(hook_fn)

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        # Example: clear request-local hook callbacks after generation.
        self.model.reset_hooks()


class MLXSteerModel:
    def __init__(self, model_id: str) -> None:
        # Example: "mlx-community/gpt-oss-20b-MXFP4-Q8".
        self.model_id = self._resolve_model_id(model_id)
        # Example: lazy-loaded outer mlx_lm model wrapper.
        self._mlx_model: Any | None = None
        # Example: lazy-loaded HF tokenizer wrapper from mlx_lm.load.
        self.tokenizer: Any | None = None
        # Example: raw HF config dict returned by mlx_lm.load(..., return_config=True).
        self.model_config: dict[str, Any] | None = None
        # Example: {"blocks.11.hook_resid_post": [fn]}.
        self._active_hooks: dict[str, list[Callable]] = {}
        # Example: {"blocks.11.hook_resid_post": tensor}.
        self._cache_collector: dict[str, torch.Tensor] | None = None
        # Example: simple namespace that mirrors the subset of HookedTransformer cfg we use.
        self.cfg = SimpleNamespace(
            device="mlx",
            default_prepend_bos=True,
            tokenizer_prepends_bos=True,
            n_layers=0,
            n_heads=0,
            d_head=0,
        )

    def _resolve_model_id(self, model_id: str) -> str:
        # Example: "openai/gpt-oss-20b".
        normalized_model_id = model_id.lower()
        # Example: MLX-native checkpoint when Neuronpedia asked for a public alias.
        if normalized_model_id in GPT_OSS_MODEL_ALIASES:
            return DEFAULT_MLX_GPT_OSS_MODEL_ID
        # Example: leave already-local model ids unchanged.
        return model_id

    def _require_mlx(self) -> tuple[Any, Any, Any, Any, Any, Any]:
        # Example: lazy import for macOS-only MLX dependencies.
        import mlx.core as mx
        # Example: stream generator for token-by-token decoding.
        from mlx_lm import load as mlx_load
        # Example: streaming helper that yields text, token id, and logprobs.
        from mlx_lm import stream_generate
        # Example: standard sampler builder for temp/top-p decoding.
        from mlx_lm.sample_utils import make_logits_processors, make_sampler
        # Example: gpt_oss module that owns the layer loop we patch.
        import mlx_lm.models.gpt_oss as gpt_oss_module

        # Example: return every imported symbol together.
        return (
            mx,
            mlx_load,
            stream_generate,
            make_sampler,
            make_logits_processors,
            gpt_oss_module,
        )

    def _ensure_loaded(self) -> None:
        # Example: skip the expensive load after the first request.
        if (
            self._mlx_model is not None
            and self.tokenizer is not None
            and self.model_config is not None
        ):
            return
        # Example: imported MLX helpers for loading and patching.
        mx, mlx_load, _, _, _, gpt_oss_module = self._require_mlx()
        # Example: model/tokenizer/config triple from mlx_lm.
        model, tokenizer, config = mlx_load(self.model_id, return_config=True)
        # Example: outer model wrapper used by mlx_lm.generate.
        self._mlx_model = model
        # Example: tokenizer with chat template support.
        self.tokenizer = tokenizer
        # Example: raw config dict with hidden size and layer count.
        self.model_config = config
        # Example: 24 for gpt-oss-20b.
        self.cfg.n_layers = int(config.get("num_hidden_layers", 0))
        # Example: 64 for gpt-oss-20b.
        self.cfg.n_heads = int(config.get("num_attention_heads", 0))
        # Example: 2880 // 64 = 45 for gpt-oss-20b.
        self.cfg.d_head = int(config.get("hidden_size", 0) / max(self.cfg.n_heads, 1))
        # Example: True when the tokenizer has a BOS token configured.
        self.cfg.default_prepend_bos = tokenizer.bos_token_id is not None
        # Example: same behavior for the older tokenizer_prepends_bos flag.
        self.cfg.tokenizer_prepends_bos = tokenizer.bos_token_id is not None
        # Example: install the per-layer residual hook patch once.
        self._patch_gpt_oss_model(gpt_oss_module, mx)
        # Example: force parameter materialization before serving requests.
        mx.eval(self._mlx_model.parameters())
        # Example: emit a readable load log.
        logger.info("Loaded MLX model %s", self.model_id)

    def _patch_gpt_oss_model(self, gpt_oss_module: Any, mx: Any) -> None:
        # Example: inner transformer stack object from mlx_lm.models.gpt_oss.Model.
        inner_model = self._mlx_model.model
        # Example: concrete inner model class used by every gpt-oss instance.
        inner_model_cls = type(inner_model)
        # Example: point this specific model instance back at the runtime wrapper.
        inner_model._neuronpedia_runtime = self
        # Example: guard against patching the class twice.
        if getattr(inner_model_cls, "_neuronpedia_hook_patch", False):
            return
        # Example: original unpatched class method for fallback behavior.
        original_call = inner_model_cls.__call__

        def patched_call(
            this: Any,
            inputs: Any,
            cache: Any = None,
            input_embeddings: Any = None,
        ) -> Any:
            # Example: MLXSteerModel wrapper attached to this specific model instance.
            runtime = getattr(this, "_neuronpedia_runtime", None)
            # Example: fallback to upstream behavior when no runtime is attached.
            if runtime is None:
                return original_call(this, inputs, cache, input_embeddings)
            # Example shape: [batch, seq, hidden].
            x = (
                input_embeddings
                if input_embeddings is not None
                else this.embed_tokens(inputs)
            )
            # Example: lazily created prompt cache for every layer.
            if cache is None:
                cache = runtime._mlx_model.make_cache()
            # Example shape: causal attention mask for full-attention layers.
            full_mask = gpt_oss_module.create_attention_mask(x, cache[this.ga_idx])
            # Example shape: sliding-window mask for SWA layers.
            swa_mask = gpt_oss_module.create_attention_mask(
                x,
                cache[this.swa_idx],
                window_size=this.window_size,
            )
            # Example: iterate through every transformer block and its cache entry.
            for layer_index, (layer, layer_cache, layer_type) in enumerate(
                zip(this.layers, cache, this.layer_types)
            ):
                # Example: choose between the two precomputed masks.
                mask = full_mask if layer_type == "full_attention" else swa_mask
                # Example shape: [batch, seq, hidden] after the current block.
                x = layer(x, mask, layer_cache)
                # Example: "blocks.11.hook_resid_post".
                hook_name = f"blocks.{layer_index}.hook_resid_post"
                # Example: optional debug/activation cache for activation endpoints.
                if runtime._cache_collector is not None:
                    # Example: torch tensor copy of the current hidden state.
                    runtime._cache_collector[hook_name] = torch.tensor(x.tolist())
                # Example: request-local hook functions for steering edits.
                for hook_fn in runtime._active_hooks.get(hook_name, []):
                    # Example: updated hidden state after additive/projection steering.
                    x = hook_fn(x, _HookRef(name=hook_name))
            # Example shape: [batch, seq, hidden] after the final norm.
            x = this.norm(x)
            # Example: same return contract as upstream GptOssMoeModel.__call__.
            return x

        # Example: patch the class-level __call__ so obj(...) uses our wrapper.
        inner_model_cls.__call__ = patched_call
        # Example: mark the class so we do not patch it again.
        inner_model_cls._neuronpedia_hook_patch = True
        # Example: preserve the original class method for debugging if needed.
        inner_model_cls._neuronpedia_original_call = original_call

    def set_seed(self, seed: int) -> None:
        # Example: ensure the model is loaded before seeding the MLX RNG.
        self._ensure_loaded()
        # Example: MLX RNG state setter.
        mx, *_ = self._require_mlx()
        # Example: reproducible request-local generation seed.
        mx.random.seed(seed)

    @property
    def layer_count(self) -> int:
        # Example: 24 for gpt-oss-20b.
        self._ensure_loaded()
        # Example: count of transformer blocks.
        return int(self.cfg.n_layers)

    def reset_hooks(self) -> None:
        # Example: remove every active steering callback.
        self._active_hooks = {}

    def hooks(self, fwd_hooks: list[tuple[str, Callable]]) -> _HookContext:
        # Example: context manager that activates request-local steering callbacks.
        return _HookContext(self, fwd_hooks)

    def to_tokens(self, text: str, prepend_bos: bool, truncate: bool = False) -> torch.Tensor:
        # Example: ensure tokenizer exists before encoding.
        self._ensure_loaded()
        # Example: [1024, 345, 789].
        token_ids = self.tokenizer.encode(text, add_special_tokens=False)
        # Example: prepend the tokenizer BOS token only when requested.
        if prepend_bos and self.tokenizer.bos_token_id is not None:
            token_ids = [self.tokenizer.bos_token_id, *token_ids]
        # Example: ignore truncation because the caller already enforces token limits.
        _ = truncate
        # Example shape: [1, seq].
        return torch.tensor([token_ids], dtype=torch.long)

    def to_str_tokens(self, text: str, prepend_bos: bool) -> list[str]:
        # Example: [1, 314, 159].
        token_ids = self.to_tokens(text, prepend_bos=prepend_bos)[0].tolist()
        # Example: one human-readable string per token id.
        return [self.tokenizer.decode([token_id]) for token_id in token_ids]

    def to_string(self, tokens: torch.Tensor | list[int]) -> str:
        # Example: ensure tokenizer exists before decoding.
        self._ensure_loaded()
        # Example: [50256] or tensor([50256]).
        token_ids = tokens.tolist() if isinstance(tokens, torch.Tensor) else tokens
        # Example: "" when the caller sliced away the leading BOS marker.
        if len(token_ids) == 0:
            return ""
        # Example: decoded text segment for one or more tokens.
        return self.tokenizer.decode(token_ids, skip_special_tokens=False)

    def run_with_cache(self, tokens: torch.Tensor) -> tuple[None, dict[str, torch.Tensor]]:
        # Example: make sure the model and tokenizer are ready.
        self._ensure_loaded()
        # Example: imported MLX core namespace.
        mx, *_ = self._require_mlx()
        # Example: per-request collector reused by the patched layer loop.
        self._cache_collector = {}
        # Example: flat token id list without the batch dimension.
        token_ids = tokens.tolist() if tokens.ndim == 1 else tokens[0].tolist()
        # Example shape: [1, seq].
        input_array = mx.array([token_ids])
        # Example: populate self._cache_collector during the forward pass.
        _ = self._mlx_model(input_array)
        # Example: detach the collector before returning to callers.
        collected_cache = self._cache_collector
        # Example: clear the mutable request-local collector slot.
        self._cache_collector = None
        # Example: mirror HookedTransformer.run_with_cache.
        return None, collected_cache or {}

    def apply_mlx_steering(
        self,
        activations: Any,
        hook_name: str,
        features: list[Any],
        strength_multiplier: float,
        steer_method: str,
        normalize_steering: bool,
    ) -> Any:
        # Example: ensure MLX helpers are available for the current request.
        self._ensure_loaded()
        # Example: imported MLX namespace for array math.
        mx, *_ = self._require_mlx()
        # Example: current hidden state tensor before edits.
        updated = activations
        # Example: apply every feature that targets the current hook.
        for feature in features:
            # Example: "blocks.11.hook_resid_post".
            feature_hook = getattr(feature, "hook", None) or ""
            # Example: skip features for other layers.
            if feature_hook != hook_name:
                continue
            # Example shape: [2880].
            vector = mx.array(feature.steering_vector.tolist() if hasattr(feature.steering_vector, "tolist") else feature.steering_vector)
            # Example: reject NaN and Inf vectors before they hit generation.
            if not bool(mx.all(mx.isfinite(vector)).item()):
                raise ValueError("Steering vector contains inf or nan values")
            # Example: optionally normalize the requested direction.
            if normalize_steering:
                # Example: scalar vector norm.
                norm = mx.linalg.norm(vector)
                # Example: reject zero vectors early.
                if float(norm.item()) == 0.0:
                    raise ValueError("Zero norm steering vector")
                # Example: unit-norm vector used by additive and cap steering.
                vector = vector / norm
            # Example: user-facing steering strength multiplied by feature strength.
            coeff = float(strength_multiplier) * float(feature.strength)
            # Example: additive steering in the residual stream.
            if steer_method == "SIMPLE_ADDITIVE":
                updated = updated + (coeff * vector)
                continue
            # Example: normalize before projection-based methods for stable geometry.
            vector_norm = mx.linalg.norm(vector)
            # Example: skip zero vectors after optional normalization checks.
            if float(vector_norm.item()) == 0.0:
                continue
            # Example: unit vector used by both projection-based methods.
            unit_vector = vector / vector_norm
            # Example shape: [batch, seq, 1].
            projection = mx.sum(updated * unit_vector, axis=-1, keepdims=True)
            # Example shape: [batch, seq, hidden].
            parallel = projection * unit_vector
            # Example: orthogonal decomposition steering.
            if steer_method == "ORTHOGONAL_DECOMP":
                updated = (updated - parallel) + (coeff * parallel)
                continue
            # Example: clamp the projection onto the steering direction.
            if steer_method == "PROJECTION_CAP":
                # Example shape: [batch, seq, 1] with only the capped component changed.
                capped_projection = mx.minimum(projection, coeff)
                # Example shape: [batch, seq, hidden].
                updated = updated + ((capped_projection - projection) * unit_vector)
                continue
            # Example: reject unsupported steering methods loudly.
            raise ValueError(f"Unsupported steer_method for MLX: {steer_method}")
        # Example: hidden state tensor after all feature edits.
        return updated

    def generate_stream(self, **kwargs: Any):
        # Example: make sure the model is loaded before generation starts.
        self._ensure_loaded()
        # Example: MLX helpers and sampling utilities.
        mx, _, stream_generate, make_sampler, make_logits_processors, _ = self._require_mlx()
        # Example shape: [1, seq] or [seq].
        input_tokens = kwargs.get("input")
        # Example: reject missing prompt tokens early.
        if input_tokens is None:
            raise ValueError("MLXSteerModel.generate_stream requires an input tensor")
        # Example: [101, 102, 103].
        prompt_ids = input_tokens[0].tolist() if getattr(input_tokens, "ndim", 1) > 1 else input_tokens.tolist()
        # Example: one generated token per SSE update.
        max_tokens_per_yield = int(kwargs.get("max_tokens_per_yield", 1))
        # Example: keep the contract aligned with the existing endpoint behavior.
        if max_tokens_per_yield != 1:
            raise ValueError("MLXSteerModel only supports max_tokens_per_yield=1")
        # Example: 64 completion tokens.
        max_new_tokens = int(kwargs.get("max_new_tokens", kwargs.get("max_tokens", 64)))
        # Example: 0.8 sampling temperature.
        temperature = float(kwargs.get("temperature", 0.0))
        # Example: 0.0 frequency penalty.
        freq_penalty = float(kwargs.get("freq_penalty", 0.0))
        # Example: sampler that matches mlx_lm CLI behavior.
        sampler = make_sampler(temp=temperature)
        # Example: processor list for frequency penalty only.
        logits_processors = make_logits_processors(frequency_penalty=freq_penalty)
        # Example: BOS token used to mimic HookedTransformer's first-yield shape.
        leading_token = self.tokenizer.bos_token_id if self.tokenizer.bos_token_id is not None else prompt_ids[0]
        # Example: token-by-token generator from mlx_lm.
        generator = stream_generate(
            self._mlx_model,
            self.tokenizer,
            prompt_ids,
            max_tokens=max_new_tokens,
            sampler=sampler,
            logits_processors=logits_processors,
        )
        # Example: first-yield sentinel so we can mirror the older API shape.
        is_first_token = True
        # Example: iterate through every generated token response.
        for response in generator:
            # Example: skip the final empty text segment that only carries finish_reason.
            if response.finish_reason is not None and response.text == "":
                continue
            # Example shape: [vocab].
            logits = torch.tensor(response.logprobs.tolist()).unsqueeze(0).unsqueeze(0)
            # Example shape on the first yield: [[bos, token]].
            result_tokens = (
                torch.tensor([[leading_token, int(response.token)]], dtype=torch.long)
                if is_first_token
                else torch.tensor([[int(response.token)]], dtype=torch.long)
            )
            # Example: only the first token carries the synthetic leading BOS marker.
            is_first_token = False
            # Example: match HookedTransformer.generate_stream(result, logits).
            yield result_tokens, logits
