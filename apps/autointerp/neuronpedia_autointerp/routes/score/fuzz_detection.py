import traceback

from fastapi import HTTPException
from neuronpedia_autointerp_client.models.np_score_fuzz_detection_type import (
    NPScoreFuzzDetectionType,
)
from neuronpedia_autointerp_client.models.score_fuzz_detection_post200_response import (
    ScoreFuzzDetectionPost200Response,
)
from neuronpedia_autointerp_client.models.score_fuzz_detection_post200_response_breakdown_inner import (
    ScoreFuzzDetectionPost200ResponseBreakdownInner,
)
from neuronpedia_autointerp_client.models.score_fuzz_detection_post_request import (
    ScoreFuzzDetectionPostRequest,
)

from neuronpedia_autointerp.utils import (
    convert_classifier_output_to_score_classifier_output,
    per_feature_scores_fuzz_detection,
)
from neuronpedia_autointerp.local_mlx import (
    LOCAL_AUTOINTERP_RUNTIME,
    activation_text_from_tokens,
)


async def generate_score_fuzz_detection(request: ScoreFuzzDetectionPostRequest):
    """
    Generate a score for a given set of activations and explanation. This endpoint expects:

    Parameters:
    - activations: A list of dictionaries, each containing a 'tokens' key with a list of token strings
                  and a 'values' key with a list of activation values.
    - explanation: The explanation to use for the score.
    - type: The scoring type to use - either "fuzz" or "detection".
    - openrouter_key: The API key to use for OpenRouter.
    - model: The model to use for the request.
    - secret: Authentication secret.

    Note: OpenRouter doesn't support log_prob, so we can't use that feature.
    We currently show 5 examples at a time (batch_size=5).
    """
    try:
        if LOCAL_AUTOINTERP_RUNTIME.supports_local_model(request.model):
            breakdown = []
            for activation in request.activations:
                activation_text = activation_text_from_tokens(activation.tokens)
                classifier_result = LOCAL_AUTOINTERP_RUNTIME.classify_activation_match(
                    activation_text=activation_text,
                    explanation_text=request.explanation,
                    model_name=request.model,
                )
                ground_truth = sum(activation.values) > 0
                prediction = bool(classifier_result.match)
                breakdown.append(
                    ScoreFuzzDetectionPost200ResponseBreakdownInner(
                        str_tokens=activation.tokens,
                        activations=activation.values,
                        distance=1 if ground_truth else -1,
                        ground_truth=ground_truth,
                        prediction=prediction,
                        highlighted=False,
                        probability=1.0 if prediction else 0.0,
                        correct=prediction == ground_truth,
                    )
                )
            score = per_feature_scores_fuzz_detection(breakdown)
            converted_breakdown = [
                convert_classifier_output_to_score_classifier_output(item)
                for item in breakdown
            ]
            return ScoreFuzzDetectionPost200Response(
                score=score,
                breakdown=converted_breakdown,
            )

        import torch
        from sae_auto_interp.clients import OpenRouter
        from sae_auto_interp.features import Example, Feature, FeatureRecord
        from sae_auto_interp.scorers import DetectionScorer, FuzzingScorer
        from sae_auto_interp.scorers.scorer import ScorerResult

        feature = Feature("feature", 0)
        activating_examples = []
        non_activating_examples = []

        for activation in request.activations:
            example = Example(activation.tokens, torch.tensor(activation.values))  # type: ignore
            if sum(activation.values) > 0:
                activating_examples.append(example)
            else:
                non_activating_examples.append(example)

        feature_record = FeatureRecord(feature)
        feature_record.test = [activating_examples]
        feature_record.extra_examples = non_activating_examples  # type: ignore
        feature_record.random_examples = non_activating_examples  # type: ignore
        feature_record.explanation = request.explanation  # type: ignore

        client = OpenRouter(api_key=request.openrouter_key, model=request.model)

        if request.type == NPScoreFuzzDetectionType.FUZZ:
            scorer = FuzzingScorer(
                client,
                tokenizer=None,  # type: ignore
                batch_size=5,
                verbose=False,
                log_prob=False,
            )
        elif request.type == NPScoreFuzzDetectionType.DETECTION:
            scorer = DetectionScorer(
                client,
                tokenizer=None,  # type: ignore
                batch_size=5,
                verbose=False,
                log_prob=False,
            )
        else:
            raise HTTPException(status_code=400, detail="Invalid scoring type")

        result: ScorerResult = await scorer.__call__(feature_record)  # type: ignore
        score = per_feature_scores_fuzz_detection(result.score)

        breakdown = [
            convert_classifier_output_to_score_classifier_output(item)
            for item in result.score
        ]

        return ScoreFuzzDetectionPost200Response(score=score, breakdown=breakdown)

    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))
