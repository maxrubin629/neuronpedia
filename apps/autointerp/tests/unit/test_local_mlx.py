from neuronpedia_autointerp.local_mlx import LocalAutointerpRuntime, activation_text_from_tokens


class FakeEmbedModel:
    def encode(self, texts, normalize_embeddings=False):
        assert normalize_embeddings is False
        assert texts == ["first text"]
        return [[3.0, 4.0, 12.0]]


def test_supports_local_model():
    runtime = LocalAutointerpRuntime()

    assert runtime.supports_local_model("gpt-oss-20b") is True
    assert runtime.supports_local_model("openai/gpt-oss-20b") is True
    assert runtime.supports_local_model("gpt-4o-mini") is False


def test_resolve_local_model_name_maps_public_alias_to_mlx_checkpoint(monkeypatch):
    monkeypatch.setattr(
        "neuronpedia_autointerp.local_mlx.DEFAULT_LOCAL_CHAT_MODEL",
        "mlx-community/gpt-oss-20b-MXFP4-Q8",
    )
    runtime = LocalAutointerpRuntime()

    resolved = runtime.resolve_local_model_name("gpt-oss-20b")

    assert resolved == "mlx-community/gpt-oss-20b-MXFP4-Q8"


def test_parse_json_object_recovers_embedded_json():
    runtime = LocalAutointerpRuntime()

    parsed = runtime._parse_json_object('Sure. {"match": true, "reason": "overlap"}')

    assert parsed == {"match": True, "reason": "overlap"}


def test_embed_texts_truncates_and_normalizes(monkeypatch):
    monkeypatch.setattr(
        "neuronpedia_autointerp.local_mlx.DEFAULT_LOCAL_EMBED_DIMENSIONS",
        2,
    )
    runtime = LocalAutointerpRuntime()
    runtime._embed_model = FakeEmbedModel()

    embeddings = runtime.embed_texts(["first text"])

    assert embeddings == [[0.6, 0.8]]


def test_activation_text_from_tokens_normalizes_whitespace():
    text = activation_text_from_tokens(["Hello", "   ", "world", "\n", "!"])

    assert text == "Hello world !"
