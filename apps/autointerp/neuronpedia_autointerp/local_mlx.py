import json
import logging
import math
import os
from dataclasses import dataclass
from typing import Any

# Example: module logger for local autointerp requests.
logger = logging.getLogger(__name__)

# Example: Neuronpedia-facing chat model aliases.
GPT_OSS_MODEL_ALIASES = {
    "gpt-oss-20b",
    "openai/gpt-oss-20b",
    "mlx-community/gpt-oss-20b-mxfp4-q4",
}

# Example: MLX-native gpt-oss checkpoint that runs on Apple Silicon.
DEFAULT_LOCAL_CHAT_MODEL = os.getenv(
    "LOCAL_AUTOINTERP_MODEL",
    "mlx-community/gpt-oss-20b-MXFP4-Q8",
)

# Example: default local embedding model id.
DEFAULT_LOCAL_EMBED_MODEL = os.getenv(
    "LOCAL_EMBED_MODEL",
    "dunzhang/stella_en_400M_v5",
)

# Example: explanation-search embedding width that matches the DB vector column.
DEFAULT_LOCAL_EMBED_DIMENSIONS = int(os.getenv("LOCAL_EMBED_DIMENSIONS", "256"))


def _apply_generic_chat_template(messages: list[dict[str, str]]) -> str:
    # Example: final prompt string consumed by mlx_lm.generate.
    prompt_text = ""
    # Example: one OpenAI-style message dict at a time.
    for message in messages:
        # Example: "user".
        role = message["role"]
        # Example: "Explain this neuron."
        content = message["content"]
        # Example: generic ChatML turn.
        prompt_text += f"<|im_start|>{role}\n{content}<|im_end|>\n"
    # Example: generation prefix for assistant output.
    prompt_text += "<|im_start|>assistant\n"
    # Example: prompt ready for tokenization.
    return prompt_text


def _normalize_text(text: str) -> str:
    # Example: "Hello   world" -> "Hello world".
    return " ".join(text.split())


def _cosine_similarity(left: list[float], right: list[float]) -> float:
    # Example: dot product numerator.
    numerator = sum(left_value * right_value for left_value, right_value in zip(left, right))
    # Example: L2 norm of the left vector.
    left_norm = math.sqrt(sum(value * value for value in left))
    # Example: L2 norm of the right vector.
    right_norm = math.sqrt(sum(value * value for value in right))
    # Example: return zero for degenerate vectors.
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    # Example: standard cosine similarity.
    return numerator / (left_norm * right_norm)


@dataclass
class LocalClassifierResult:
    # Example: true when the explanation matches the activation text.
    match: bool
    # Example: short explanation string from the model.
    reason: str


class LocalAutointerpRuntime:
    def __init__(self) -> None:
        # Example: lazily loaded mlx_lm model object.
        self._chat_model: Any | None = None
        # Example: lazily loaded tokenizer object from mlx_lm.load.
        self._chat_tokenizer: Any | None = None
        # Example: "openai/gpt-oss-20b".
        self._chat_model_name: str | None = None
        # Example: lazily loaded local embedding model.
        self._embed_model: Any | None = None

    def _require_mlx(self) -> tuple[Any, Any, Any, Any]:
        # Example: MLX array namespace.
        import mlx.core as mx
        # Example: MLX-LM loading helper.
        from mlx_lm import generate, load
        # Example: MLX sampling utility.
        from mlx_lm.sample_utils import make_sampler

        # Example: imported helpers returned together.
        return mx, load, generate, make_sampler

    def _ensure_chat_model(self, model_name: str) -> None:
        # Example: MLX-native checkpoint id after alias normalization.
        resolved_model_name = self.resolve_local_model_name(model_name)
        # Example: skip reload when the same chat model is already resident.
        if (
            self._chat_model is not None
            and self._chat_tokenizer is not None
            and self._chat_model_name == resolved_model_name
        ):
            return
        # Example: load MLX-backed gpt-oss.
        _, load, _, _ = self._require_mlx()
        # Example: model/tokenizer pair from mlx_lm.
        model, tokenizer = load(resolved_model_name)
        # Example: cached chat model.
        self._chat_model = model
        # Example: cached tokenizer.
        self._chat_tokenizer = tokenizer
        # Example: last loaded local chat model id.
        self._chat_model_name = resolved_model_name
        # Example: load log for the first request.
        logger.info("Loaded local chat model %s", resolved_model_name)

    def _ensure_embed_model(self) -> None:
        # Example: no-op once the sentence-transformer model is loaded.
        if self._embed_model is not None:
            return
        # Example: lazy import so the module can load before optional deps are installed.
        from sentence_transformers import SentenceTransformer
        # Example: local embedding model on CPU or MPS.
        self._embed_model = SentenceTransformer(
            DEFAULT_LOCAL_EMBED_MODEL,
            trust_remote_code=True,  # type: ignore[call-arg]
        )
        # Example: informative fallback log until the MLX embedding conversion lands.
        logger.info("Loaded local embedding model %s", DEFAULT_LOCAL_EMBED_MODEL)

    def supports_local_model(self, model_name: str | None) -> bool:
        # Example: "" when the caller did not specify a model.
        normalized_model_name = (model_name or "").lower()
        # Example: False for empty or unsupported models.
        if normalized_model_name == "":
            return False
        # Example: True for every supported gpt-oss alias.
        return normalized_model_name in GPT_OSS_MODEL_ALIASES

    def resolve_local_model_name(self, model_name: str | None) -> str:
        # Example: "gpt-oss-20b".
        normalized_model_name = (model_name or "").lower()
        # Example: env-backed MLX checkpoint id when the caller used a public alias.
        if normalized_model_name in GPT_OSS_MODEL_ALIASES:
            return DEFAULT_LOCAL_CHAT_MODEL
        # Example: fallback for future explicitly local model ids.
        return model_name or DEFAULT_LOCAL_CHAT_MODEL

    def _parse_json_object(self, response_text: str) -> dict[str, Any]:
        # Example: "{\"match\": true, \"reason\": \"exact overlap\"}".
        stripped_response = response_text.strip()
        # Example: direct parse when the model followed instructions perfectly.
        try:
            return json.loads(stripped_response)
        except json.JSONDecodeError:
            pass
        # Example: 17 for "Here is JSON: { ... }".
        start_index = stripped_response.find("{")
        # Example: 58 for "Here is JSON: { ... }".
        end_index = stripped_response.rfind("}")
        # Example: fail loudly when no JSON object exists in the response.
        if start_index == -1 or end_index == -1 or end_index < start_index:
            raise ValueError("Local model did not return a JSON object")
        # Example: "{...}" substring extracted from a chatty response.
        json_slice = stripped_response[start_index : end_index + 1]
        # Example: parsed JSON dictionary.
        return json.loads(json_slice)

    def complete(
        self,
        model_name: str,
        system: str | None,
        messages: list[dict[str, str]],
        max_tokens: int,
        temperature: float,
        response_format: str | None = None,
    ) -> str:
        # Example: "openai/gpt-oss-20b".
        model_to_load = model_name or DEFAULT_LOCAL_CHAT_MODEL
        # Example: ensure the MLX chat model exists before generation.
        self._ensure_chat_model(model_to_load)
        # Example: prepend the optional system instruction when present.
        prompt_messages = ([{"role": "system", "content": system}] if system else []) + messages
        # Example: stricter instruction when a JSON object is expected.
        if response_format == "json_object":
            prompt_messages = [
                *prompt_messages,
                {
                    "role": "system",
                    "content": "Return exactly one valid JSON object and no extra prose.",
                },
            ]
        # Example: preferred tokenizer-provided chat template path.
        if hasattr(self._chat_tokenizer, "apply_chat_template") and self._chat_tokenizer.chat_template is not None:
            prompt_text = self._chat_tokenizer.apply_chat_template(
                prompt_messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        else:
            # Example: generic fallback when no tokenizer template exists.
            prompt_text = _apply_generic_chat_template(prompt_messages)
        # Example: imported MLX generation helpers.
        _, _, generate, make_sampler = self._require_mlx()
        # Example: temperature-aware sampler for local generation.
        sampler = make_sampler(temp=temperature)
        # Example: raw generated model output string.
        completion_text = generate(
            self._chat_model,
            self._chat_tokenizer,
            prompt_text,
            sampler=sampler,
            max_tokens=max_tokens,
            verbose=False,
        )
        # Example: trimmed completion string returned to the caller.
        return completion_text.strip()

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        # Example: empty batch shortcut for explanation search.
        if len(texts) == 0:
            return []
        # Example: ensure the local embedding model is resident.
        self._ensure_embed_model()
        # Example: local embeddings as a list of Python float vectors.
        encoded_vectors = self._embed_model.encode(
            texts,
            normalize_embeddings=False,
        )
        # Example: support both numpy-like arrays and plain Python lists.
        vectors = (
            encoded_vectors.tolist()
            if hasattr(encoded_vectors, "tolist")
            else encoded_vectors
        )
        # Example: final list of 256-dimensional normalized vectors.
        normalized_vectors: list[list[float]] = []
        # Example: one raw embedding vector at a time.
        for vector in vectors:
            # Example: first 256 coordinates to preserve DB compatibility.
            sliced_vector = [float(value) for value in vector[:DEFAULT_LOCAL_EMBED_DIMENSIONS]]
            # Example: Euclidean norm of the sliced vector.
            vector_norm = math.sqrt(sum(value * value for value in sliced_vector))
            # Example: stable zero vector when the embedder returned all zeros.
            if vector_norm == 0.0:
                normalized_vectors.append(sliced_vector)
                continue
            # Example: unit-normalized 256-dimensional embedding.
            normalized_vectors.append([value / vector_norm for value in sliced_vector])
        # Example: stable list-of-list return shape.
        return normalized_vectors

    def explain_activations(self, activations: list[Any], model_name: str) -> str:
        # Example: one formatted activation block per stored example.
        activation_blocks = []
        # Example: build one readable training example at a time.
        for activation in activations:
            # Example: "token<TAB>value" lines for a single text.
            rows = [f"{token}\t{value}" for token, value in zip(activation.tokens, activation.values)]
            # Example: one full activation example block.
            activation_blocks.append("<start>\n" + "\n".join(rows) + "\n<end>")
        # Example: system instruction preserved from the existing explainer behavior.
        system = (
            "We're studying a neuron in a neural network. "
            "Summarize in one concise sentence what the neuron is looking for."
        )
        # Example: single user prompt containing every activation example.
        user_prompt = (
            "Neuron activations:\n"
            + "\n".join(activation_blocks)
            + "\n\nOnly answer with the explanation itself."
        )
        # Example: final explanation string from the local chat model.
        return self.complete(
            model_name=model_name,
            system=system,
            messages=[{"role": "user", "content": user_prompt}],
            max_tokens=120,
            temperature=0.0,
        )

    def classify_activation_match(
        self,
        activation_text: str,
        explanation_text: str,
        model_name: str,
    ) -> LocalClassifierResult:
        # Example: deterministic classifier system instruction.
        system = "Decide whether the explanation matches the highlighted activation text."
        # Example: strict JSON response request for easy parsing.
        user_prompt = (
            f"Activation text: {activation_text}\n"
            f"Explanation: {explanation_text}\n"
            'Respond with JSON like {"match": true, "reason": "short explanation"}'
        )
        # Example: raw JSON string from the local chat model.
        response_text = self.complete(
            model_name=model_name,
            system=system,
            messages=[{"role": "user", "content": user_prompt}],
            max_tokens=120,
            temperature=0.0,
            response_format="json_object",
        )
        # Example: parsed dict with "match" and "reason" keys.
        parsed = self._parse_json_object(response_text)
        # Example: normalized classifier result object.
        return LocalClassifierResult(
            match=bool(parsed.get("match", False)),
            reason=str(parsed.get("reason", "")),
        )

    def score_embedding(
        self,
        explanation_text: str,
        texts: list[str],
    ) -> list[float]:
        # Example: [explanation_embedding, *activation_embeddings].
        embeddings = self.embed_texts([explanation_text, *texts])
        # Example: first vector corresponds to the explanation text.
        explanation_embedding = embeddings[0]
        # Example: one similarity score per activation text.
        return [
            _cosine_similarity(explanation_embedding, text_embedding)
            for text_embedding in embeddings[1:]
        ]


# Example: process-wide singleton used by FastAPI handlers.
LOCAL_AUTOINTERP_RUNTIME = LocalAutointerpRuntime()


def activation_text_from_tokens(tokens: list[str]) -> str:
    # Example: "New York City".
    return _normalize_text("".join(tokens))
