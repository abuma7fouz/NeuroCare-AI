"""Faithfulness metric implementation evaluating factual grounding and hallucination in RAG answers."""
import re
from typing import List, Dict, Any, Optional

class FaithfulnessMetric:
    """Calculates Faithfulness in [0.0, 1.0] measuring if generated answer claims are supported by context."""

    def __init__(self, entailment_threshold: float = 0.55):
        self.entailment_threshold = entailment_threshold

    def calculate(
        self,
        generated_answer: str,
        retrieved_chunks: List[Dict[str, Any]],
        question: str
    ) -> Dict[str, Any]:
        """Calculates Faithfulness score.

        Returns:
            Dict containing score in [0.0, 1.0], total claims, and supported claims.
        """
        if not generated_answer or not generated_answer.strip():
            return {"score": 0.0, "total_claims": 0, "supported_claims": 0, "claim_details": []}

        # Check for standard refusal statement
        refusal_phrases = [
            "do not have sufficient information",
            "insufficient information",
            "not mentioned in the provided context",
            "context does not contain",
            "no information provided"
        ]
        is_refusal = any(p in generated_answer.lower() for p in refusal_phrases)
        if is_refusal:
            # If system explicitly and faithfully refuses when context is empty or inadequate
            return {"score": 1.0, "total_claims": 1, "supported_claims": 1, "is_refusal": True, "claim_details": [{"claim": generated_answer, "supported": True}]}

        combined_context = " ".join([c.get("text", "") for c in retrieved_chunks])
        claims = self._extract_claims(generated_answer)
        if not claims:
            return {"score": 1.0, "total_claims": 0, "supported_claims": 0, "claim_details": []}

        supported_count = 0
        details = []

        for claim in claims:
            is_sup = self._is_claim_supported(claim, combined_context)
            if is_sup:
                supported_count += 1
            details.append({"claim": claim, "supported": is_sup})

        score = supported_count / len(claims) if claims else 0.0
        return {
            "score": round(float(score), 4),
            "total_claims": len(claims),
            "supported_claims": supported_count,
            "claim_details": details
        }

    def _extract_claims(self, answer: str) -> List[str]:
        """Splits generated response into atomic sentences/claims."""
        # Split on sentence end punctuation
        raw_sentences = re.split(r'(?<=[.!?])\s+', answer)
        claims = []
        for s in raw_sentences:
            s_clean = s.strip()
            if len(s_clean.split()) >= 3:
                claims.append(s_clean)
        return claims if claims else [answer.strip()]

    def _is_claim_supported(self, claim: str, context: str) -> bool:
        """Determines whether a claim's semantic and numerical assertions are grounded in the context."""
        claim_clean = re.sub(r'[^a-z0-9]', '', claim.lower())
        context_clean = re.sub(r'[^a-z0-9]', '', context.lower())

        if claim_clean in context_clean:
            return True

        claim_tokens = set(re.findall(r'\b[a-z0-9\.\%\-\/]{3,}\b', claim.lower()))
        context_tokens = set(re.findall(r'\b[a-z0-9\.\%\-\/]{3,}\b', context.lower()))

        stopwords = {'with', 'from', 'that', 'this', 'have', 'were', 'been', 'which', 'their', 'about', 'these', 'could', 'should', 'would', 'other'}
        informative_tokens = claim_tokens - stopwords

        if not informative_tokens:
            return True

        overlap = informative_tokens.intersection(context_tokens)
        overlap_ratio = len(overlap) / len(informative_tokens)

        # Numbers must match if present in claim
        claim_numbers = set(re.findall(r'\b\d+(?:\.\d+)?%?\b', claim))
        context_numbers = set(re.findall(r'\b\d+(?:\.\d+)?%?\b', context))
        
        numbers_match = claim_numbers.issubset(context_numbers) if claim_numbers else True

        if numbers_match and overlap_ratio >= self.entailment_threshold:
            return True

        return False
