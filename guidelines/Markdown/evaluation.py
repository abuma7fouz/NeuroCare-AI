"""Evaluation metrics for RAG benchmark: Context Precision, Context Recall, Faithfulness."""
import re
import numpy as np
from typing import List, Dict, Any, Set

class MarkdownEvaluator:
    """Evaluates RAG results against reference answers and contexts across 3 core metrics."""

    @staticmethod
    def _clean_tokens(text: str) -> Set[str]:
        words = re.findall(r'\b[a-zA-Z0-9_\-\.\%]+\b', text.lower())
        stopwords = {
            "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "of", "with",
            "by", "from", "up", "about", "into", "over", "after", "is", "are", "was", "were",
            "be", "been", "being", "have", "has", "had", "do", "does", "did", "can", "could",
            "will", "would", "shall", "should", "may", "might", "must", "it", "its", "that",
            "which", "who", "whom", "this", "these", "those", "am", "as", "if", "than", "then"
        }
        return {w for w in words if len(w) > 1 and w not in stopwords}

    def evaluate_context_precision(
        self,
        retrieved_chunks: List[Dict[str, Any]],
        reference_contexts: List[str],
        reference_answer: str,
        question: str
    ) -> float:
        """Calculates Context Precision@K based on precision at relevant retrieval ranks."""
        if not retrieved_chunks:
            return 0.0

        ref_tokens = set()
        for ctx in reference_contexts:
            ref_tokens.update(self._clean_tokens(ctx))
        ref_tokens.update(self._clean_tokens(reference_answer))

        relevance_vector = []
        for chunk in retrieved_chunks:
            chunk_tokens = self._clean_tokens(chunk.get("text", ""))
            overlap = len(ref_tokens.intersection(chunk_tokens))
            is_relevant = 1 if overlap >= 3 or (len(ref_tokens) > 0 and overlap / len(ref_tokens) >= 0.20) else 0
            relevance_vector.append(is_relevant)

        total_relevant = sum(relevance_vector)
        if total_relevant == 0:
            return 0.0

        precisions = []
        running_rel = 0
        for k, rel in enumerate(relevance_vector, start=1):
            if rel == 1:
                running_rel += 1
                precisions.append(running_rel / k)

        return round(float(np.mean(precisions)) if precisions else 0.0, 4)

    def evaluate_context_recall(
        self,
        retrieved_chunks: List[Dict[str, Any]],
        reference_contexts: List[str],
        reference_answer: str,
        question: str
    ) -> float:
        """Calculates Context Recall based on reference context coverage."""
        all_retrieved_text = " ".join([c.get("text", "") for c in retrieved_chunks])
        retrieved_tokens = self._clean_tokens(all_retrieved_text)

        assertions = reference_contexts if reference_contexts else [reference_answer]
        if not assertions:
            return 1.0

        covered = 0
        for assertion in assertions:
            a_tokens = self._clean_tokens(assertion)
            if not a_tokens:
                covered += 1
                continue
            overlap = len(a_tokens.intersection(retrieved_tokens))
            coverage_ratio = overlap / len(a_tokens)
            if coverage_ratio >= 0.40:
                covered += 1

        return round(float(covered / len(assertions)), 4)

    def evaluate_faithfulness(
        self,
        generated_answer: str,
        retrieved_chunks: List[Dict[str, Any]],
        question: str
    ) -> float:
        """Calculates Faithfulness by verifying generated claims against retrieved context."""
        if not generated_answer or "insufficient information" in generated_answer.lower():
            return 1.0

        all_retrieved_text = " ".join([c.get("text", "") for c in retrieved_chunks])
        context_tokens = self._clean_tokens(all_retrieved_text)

        # Split into sentences / claims
        sentences = [s.strip() for s in re.split(r'[.!?]+', generated_answer) if s.strip()]
        if not sentences:
            return 1.0

        supported = 0
        for sentence in sentences:
            s_tokens = self._clean_tokens(sentence)
            if not s_tokens:
                supported += 1
                continue
            overlap = len(s_tokens.intersection(context_tokens))
            ratio = overlap / len(s_tokens)
            if ratio >= 0.50:
                supported += 1

        return round(float(supported / len(sentences)), 4)

    def evaluate_experiment(self, samples: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Evaluates all samples and computes aggregate mean metric scores."""
        cp_list = []
        cr_list = []
        f_list = []
        per_sample = []

        for sample in samples:
            cp = self.evaluate_context_precision(
                retrieved_chunks=sample["retrieved_chunks"],
                reference_contexts=sample.get("reference_contexts", []),
                reference_answer=sample.get("reference_answer", ""),
                question=sample["question"]
            )
            cr = self.evaluate_context_recall(
                retrieved_chunks=sample["retrieved_chunks"],
                reference_contexts=sample.get("reference_contexts", []),
                reference_answer=sample.get("reference_answer", ""),
                question=sample["question"]
            )
            f = self.evaluate_faithfulness(
                generated_answer=sample["generated_answer"],
                retrieved_chunks=sample["retrieved_chunks"],
                question=sample["question"]
            )

            cp_list.append(cp)
            cr_list.append(cr)
            f_list.append(f)

            per_sample.append({
                "id": sample.get("id"),
                "question": sample["question"],
                "generated_answer": sample["generated_answer"],
                "reference_answer": sample.get("reference_answer", ""),
                "metrics": {
                    "context_precision": cp,
                    "context_recall": cr,
                    "faithfulness": f
                },
                "retrieval_latency_ms": sample.get("retrieval_latency_ms", 0.0),
                "generation_latency_ms": sample.get("generation_latency_ms", 0.0)
            })

        return {
            "summary": {
                "context_precision": round(float(np.mean(cp_list)), 4) if cp_list else 0.0,
                "context_recall": round(float(np.mean(cr_list)), 4) if cr_list else 0.0,
                "faithfulness": round(float(np.mean(f_list)), 4) if f_list else 0.0,
                "total_evaluated_questions": len(samples)
            },
            "per_sample_results": per_sample
        }
