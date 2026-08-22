"""Context Precision metric implementation for RAG retrieval ranking evaluation."""
import re
from typing import List, Dict, Any, Optional
from src.utils.logger import logger

class ContextPrecisionMetric:
    """Calculates Context Precision@K measuring how prominently relevant chunks are ranked."""

    def __init__(self, relevance_threshold: float = 0.45):
        self.relevance_threshold = relevance_threshold

    def calculate(
        self,
        retrieved_chunks: List[Dict[str, Any]],
        reference_contexts: List[str],
        reference_answer: str,
        question: str
    ) -> Dict[str, Any]:
        """Calculates Context Precision@K.

        Returns:
            Dict containing score in [0.0, 1.0], per-rank precision, and relevance labels.
        """
        if not retrieved_chunks or (not reference_contexts and not reference_answer):
            return {"score": 0.0, "relevance_vector": [], "precision_at_k": []}

        ref_texts = reference_contexts if reference_contexts else [reference_answer]
        rel_vector: List[int] = []
        
        for chunk in retrieved_chunks:
            chunk_text = chunk.get("text", "")
            is_rel = 1 if self._is_relevant(chunk_text, ref_texts, reference_answer, question) else 0
            rel_vector.append(is_rel)

        total_relevant = sum(rel_vector)
        if total_relevant == 0:
            return {
                "score": 0.0,
                "relevance_vector": rel_vector,
                "precision_at_k": [0.0] * len(rel_vector)
            }

        precision_at_k: List[float] = []
        cumulative_rel = 0
        weighted_precisions = 0.0

        for k, rel in enumerate(rel_vector, start=1):
            if rel == 1:
                cumulative_rel += 1
                prec_k = cumulative_rel / k
                weighted_precisions += prec_k
                precision_at_k.append(round(prec_k, 4))
            else:
                prec_k = cumulative_rel / k
                precision_at_k.append(round(prec_k, 4))

        score = weighted_precisions / total_relevant
        return {
            "score": round(float(score), 4),
            "relevance_vector": rel_vector,
            "precision_at_k": precision_at_k,
            "total_relevant": total_relevant,
            "total_retrieved": len(retrieved_chunks)
        }

    def _is_relevant(self, chunk_text: str, ref_texts: List[str], ref_answer: str, question: str) -> bool:
        """Determines if a retrieved chunk is relevant to the ground truth reference context."""
        chunk_clean = self._clean_text(chunk_text)
        
        # Check against reference contexts and reference answer
        targets = ref_texts + [ref_answer]
        for target in targets:
            target_clean = self._clean_text(target)
            if not target_clean:
                continue

            # 1. Exact or substantial substring inclusion
            if target_clean in chunk_clean or chunk_clean in target_clean:
                return True

            # 2. Key entity / numbers / term overlap
            # Extract key tokens (words of length >= 4 and numeric digits)
            target_tokens = set(re.findall(r'\b[A-Za-z0-9\.\%\-\/]{3,}\b', target.lower()))
            chunk_tokens = set(re.findall(r'\b[A-Za-z0-9\.\%\-\/]{3,}\b', chunk_text.lower()))
            
            # Remove high-frequency stopwords
            stopwords = {'with', 'from', 'that', 'this', 'have', 'were', 'been', 'which', 'their', 'about', 'these', 'could', 'should', 'would', 'other'}
            target_informative = target_tokens - stopwords
            
            if target_informative:
                overlap = target_informative.intersection(chunk_tokens)
                overlap_ratio = len(overlap) / len(target_informative)
                
                # If overlap ratio exceeds threshold or all numbers in target appear in chunk
                target_numbers = set(re.findall(r'\b\d+(?:\.\d+)?%?\b', target))
                chunk_numbers = set(re.findall(r'\b\d+(?:\.\d+)?%?\b', chunk_text))
                number_match = bool(target_numbers and target_numbers.issubset(chunk_numbers))

                if overlap_ratio >= self.relevance_threshold or (number_match and overlap_ratio >= 0.30):
                    return True

        return False

    @staticmethod
    def _clean_text(text: str) -> str:
        return re.sub(r'[^a-z0-9]', '', text.lower())
