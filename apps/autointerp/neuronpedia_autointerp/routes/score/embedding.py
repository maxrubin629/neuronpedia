import traceback

from fastapi import HTTPException
from neuronpedia_autointerp_client.models.score_embedding_post200_response_breakdown_inner import (
    ScoreEmbeddingPost200ResponseBreakdownInner,
)
from neuronpedia_autointerp.utils import per_feature_scores_embedding
from neuronpedia_autointerp_client.models.score_embedding_post200_response import (
    ScoreEmbeddingPost200Response,
)
from neuronpedia_autointerp_client.models.score_embedding_post_request import (
    ScoreEmbeddingPostRequest,
)

from neuronpedia_autointerp.local_mlx import (
    LOCAL_AUTOINTERP_RUNTIME,
    activation_text_from_tokens,
)


async def generate_score_embedding(request: ScoreEmbeddingPostRequest):
    """
    Generate a score for a given set of activations and explanation. This endpoint expects:

    Parameters:
    - activations: A list of dictionaries, each containing a 'tokens' key with a list of token strings
                  and a 'values' key with a list of activation values.
    - explanation: The explanation to use for the score.
    - secret: The secret to authenticate the request.

    Returns a score based on embedding similarity and a detailed breakdown of the scoring.
    """
    try:
        texts = [activation_text_from_tokens(activation.tokens) for activation in request.activations]
        similarities = LOCAL_AUTOINTERP_RUNTIME.score_embedding(
            request.explanation,
            texts,
        )
        breakdown = [
            ScoreEmbeddingPost200ResponseBreakdownInner(
                text=text,
                distance=1 if sum(activation.values) > 0 else -1,
                similarity=similarity,
            )
            for activation, text, similarity in zip(request.activations, texts, similarities)
        ]
        score = per_feature_scores_embedding(
            [
                {"distance": item.distance, "similarity": item.similarity}
                for item in breakdown
            ]
        )
        return ScoreEmbeddingPost200Response(score=score, breakdown=breakdown)

    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))
