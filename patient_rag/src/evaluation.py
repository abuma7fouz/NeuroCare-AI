"""
Evaluation Engine for Patient RAG.
Implements Context Precision, Context Recall, and Faithfulness metrics.
"""
import re
import numpy as np
from typing import List, Dict, Any, Optional


class ContextPrecisionMetric:
    """Calculates Context Precision@K measuring whether relevant chunks are ranked at top positions."""

    def __init__(self, relevance_threshold: float = 0.40):
        self.relevance_threshold = relevance_threshold

    def calculate(
        self,
        retrieved_chunks: List[Dict[str, Any]],
        reference_contexts: List[str],
        reference_answer: str,
        question: str
    ) -> Dict[str, Any]:
        if not retrieved_chunks or (not reference_contexts and not reference_answer):
            return {"score": 0.0, "relevance_vector": [], "precision_at_k": []}

        ref_texts = reference_contexts if reference_contexts else [reference_answer]
        rel_vector: List[int] = []

        for chunk in retrieved_chunks:
            chunk_text = chunk.get("text", "")
            is_rel = 1 if self._is_relevant(chunk_text, ref_texts, reference_answer) else 0
            rel_vector.append(is_rel)

        total_relevant = sum(rel_vector)
        if total_relevant == 0:
            return {
                "score": 0.0,
                "relevance_vector": rel_vector,
                "precision_at_k": [0.0] * len(rel_vector),
                "total_relevant": 0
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

    def _is_relevant(self, chunk_text: str, ref_texts: List[str], ref_answer: str) -> bool:
        """Checks semantic and entity overlap between retrieved chunk and reference facts."""
        chunk_clean = re.sub(r'[^a-z0-9]', '', chunk_text.lower())

        targets = ref_texts + [ref_answer]
        for target in targets:
            target_clean = re.sub(r'[^a-z0-9]', '', target.lower())
            if not target_clean:
                continue

            if target_clean in chunk_clean or chunk_clean in target_clean:
                return True

            target_tokens = set(re.findall(r'\b[a-z0-9\.\%\-\/]{3,}\b', target.lower()))
            chunk_tokens = set(re.findall(r'\b[a-z0-9\.\%\-\/]{3,}\b', chunk_text.lower()))

            stopwords = {'with', 'from', 'that', 'this', 'have', 'were', 'been', 'which', 'their', 'about', 'these', 'could', 'should', 'would', 'patient'}
            informative_tokens = target_tokens - stopwords

            if informative_tokens:
                overlap = informative_tokens.intersection(chunk_tokens)
                overlap_ratio = len(overlap) / len(informative_tokens)

                target_numbers = set(re.findall(r'\b\d+(?:\.\d+)?%?\b', target))
                chunk_numbers = set(re.findall(r'\b\d+(?:\.\d+)?%?\b', chunk_text))
                number_match = bool(target_numbers and target_numbers.issubset(chunk_numbers))

                if overlap_ratio >= self.relevance_threshold or (number_match and overlap_ratio >= 0.25):
                    return True

        return False


class ContextRecallMetric:
    """Calculates Context Recall measuring whether retrieved chunks cover reference statements."""

    def __init__(self, coverage_threshold: float = 0.45):
        self.coverage_threshold = coverage_threshold

    def calculate(
        self,
        retrieved_chunks: List[Dict[str, Any]],
        reference_contexts: List[str],
        reference_answer: str,
        question: str
    ) -> Dict[str, Any]:
        statements = self._extract_statements(reference_contexts, reference_answer)
        if not statements:
            return {"score": 1.0, "total_statements": 0, "covered_statements": 0, "statement_details": []}

        combined_retrieved = " ".join([c.get("text", "") for c in retrieved_chunks])

        covered_count = 0
        details = []

        for stmt in statements:
            is_cov = self._is_statement_covered(stmt, combined_retrieved)
            if is_cov:
                covered_count += 1
            details.append({"statement": stmt, "covered": is_cov})

        score = covered_count / len(statements) if statements else 0.0
        return {
            "score": round(float(score), 4),
            "total_statements": len(statements),
            "covered_statements": covered_count,
            "statement_details": details
        }

    def _extract_statements(self, reference_contexts: List[str], reference_answer: str) -> List[str]:
        raw_sources = reference_contexts if reference_contexts else [reference_answer]
        statements = []

        for text in raw_sources:
            clauses = re.split(r'(?:\. |\; |\n- |\n\d+\. |\n)', text)
            for c in clauses:
                cleaned = c.strip(" .-;\n\t")
                if len(cleaned.split()) >= 3:
                    statements.append(cleaned)

        if not statements and reference_answer:
            statements.append(reference_answer.strip())

        return statements

    def _is_statement_covered(self, statement: str, context_text: str) -> bool:
        stmt_clean = re.sub(r'[^a-z0-9]', '', statement.lower())
        context_clean = re.sub(r'[^a-z0-9]', '', context_text.lower())

        if stmt_clean in context_clean:
            return True

        stmt_tokens = set(re.findall(r'\b[a-z0-9\.\%\-\/]{3,}\b', statement.lower()))
        context_tokens = set(re.findall(r'\b[a-z0-9\.\%\-\/]{3,}\b', context_text.lower()))

        stopwords = {'with', 'from', 'that', 'this', 'have', 'were', 'been', 'which', 'their', 'about', 'these', 'could', 'should', 'would', 'patient'}
        informative_tokens = stmt_tokens - stopwords

        if not informative_tokens:
            return True

        overlap = informative_tokens.intersection(context_tokens)
        overlap_ratio = len(overlap) / len(informative_tokens)

        stmt_numbers = set(re.findall(r'\b\d+(?:\.\d+)?%?\b', statement))
        context_numbers = set(re.findall(r'\b\d+(?:\.\d+)?%?\b', context_text))
        numbers_match = stmt_numbers.issubset(context_numbers) if stmt_numbers else True

        if numbers_match and overlap_ratio >= self.coverage_threshold:
            return True

        if overlap_ratio >= 0.65:
            return True

        return False


class FaithfulnessMetric:
    """Calculates Faithfulness in [0.0, 1.0] measuring if generated answer claims are supported by context."""

    def __init__(self, entailment_threshold: float = 0.50):
        self.entailment_threshold = entailment_threshold

    def calculate(
        self,
        generated_answer: str,
        retrieved_chunks: List[Dict[str, Any]],
        question: str
    ) -> Dict[str, Any]:
        if not generated_answer or not generated_answer.strip():
            return {"score": 0.0, "total_claims": 0, "supported_claims": 0, "claim_details": []}

        refusal_phrases = [
            "do not have sufficient information",
            "insufficient information",
            "not mentioned in the provided context",
            "context does not contain",
            "no information provided",
            "not available in the provided context"
        ]
        is_refusal = any(p in generated_answer.lower() for p in refusal_phrases)
        if is_refusal:
            return {
                "score": 1.0,
                "total_claims": 1,
                "supported_claims": 1,
                "is_refusal": True,
                "claim_details": [{"claim": generated_answer, "supported": True}]
            }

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
        raw_sentences = re.split(r'(?<=[.!?])\s+', answer)
        claims = []
        for s in raw_sentences:
            s_clean = s.strip()
            if len(s_clean.split()) >= 2:
                claims.append(s_clean)
        return claims if claims else [answer.strip()]

    def _is_claim_supported(self, claim: str, context: str) -> bool:
        claim_clean = re.sub(r'[^a-z0-9]', '', claim.lower())
        context_clean = re.sub(r'[^a-z0-9]', '', context.lower())

        if claim_clean in context_clean:
            return True

        claim_tokens = set(re.findall(r'\b[a-z0-9\.\%\-\/]{3,}\b', claim.lower()))
        context_tokens = set(re.findall(r'\b[a-z0-9\.\%\-\/]{3,}\b', context.lower()))

        stopwords = {'with', 'from', 'that', 'this', 'have', 'were', 'been', 'which', 'their', 'about', 'these', 'could', 'should', 'would', 'patient', 'the', 'and', 'for'}
        informative_tokens = claim_tokens - stopwords

        if not informative_tokens:
            return True

        overlap = informative_tokens.intersection(context_tokens)
        overlap_ratio = len(overlap) / len(informative_tokens)

        claim_numbers = set(re.findall(r'\b\d+(?:\.\d+)?%?\b', claim))
        context_numbers = set(re.findall(r'\b\d+(?:\.\d+)?%?\b', context))
        numbers_match = claim_numbers.issubset(context_numbers) if claim_numbers else True

        if numbers_match and overlap_ratio >= self.entailment_threshold:
            return True

        if overlap_ratio >= 0.70:
            return True

        return False


class PatientRAGEvaluator:
    """Unified evaluator running Context Precision, Context Recall, and Faithfulness."""

    def __init__(self, relevance_th: float = 0.40, coverage_th: float = 0.45, faith_th: float = 0.50):
        self.context_precision_metric = ContextPrecisionMetric(relevance_threshold=relevance_th)
        self.context_recall_metric = ContextRecallMetric(coverage_threshold=coverage_th)
        self.faithfulness_metric = FaithfulnessMetric(entailment_threshold=faith_th)

    def evaluate_sample(
        self,
        question: str,
        retrieved_chunks: List[Dict[str, Any]],
        generated_answer: str,
        reference_contexts: List[str],
        reference_answer: str
    ) -> Dict[str, Any]:
        cp_res = self.context_precision_metric.calculate(
            retrieved_chunks=retrieved_chunks,
            reference_contexts=reference_contexts,
            reference_answer=reference_answer,
            question=question
        )

        cr_res = self.context_recall_metric.calculate(
            retrieved_chunks=retrieved_chunks,
            reference_contexts=reference_contexts,
            reference_answer=reference_answer,
            question=question
        )

        f_res = self.faithfulness_metric.calculate(
            generated_answer=generated_answer,
            retrieved_chunks=retrieved_chunks,
            question=question
        )

        return {
            "context_precision": cp_res["score"],
            "context_recall": cr_res["score"],
            "faithfulness": f_res["score"],
            "details": {
                "context_precision": cp_res,
                "context_recall": cr_res,
                "faithfulness": f_res
            }
        }

    def evaluate_experiment(self, samples: List[Dict[str, Any]]) -> Dict[str, Any]:
        per_sample_results = []
        cp_scores = []
        cr_scores = []
        f_scores = []

        for s in samples:
            res = self.evaluate_sample(
                question=s["question"],
                retrieved_chunks=s["retrieved_chunks"],
                generated_answer=s["generated_answer"],
                reference_contexts=s.get("reference_contexts", []),
                reference_answer=s.get("reference_answer", "")
            )

            record = {
                "id": s.get("id"),
                "patient_id": s.get("patient_id"),
                "patient_name": s.get("patient_name"),
                "question": s["question"],
                "generated_answer": s["generated_answer"],
                "reference_answer": s.get("reference_answer", ""),
                "metrics": {
                    "context_precision": res["context_precision"],
                    "context_recall": res["context_recall"],
                    "faithfulness": res["faithfulness"]
                },
                "retrieval_latency_ms": s.get("retrieval_latency_ms", 0.0),
                "generation_latency_ms": s.get("generation_latency_ms", 0.0),
                "retrieved_chunk_ids": [c.get("chunk_id") for c in s.get("retrieved_chunks", [])],
                "details": res["details"]
            }
            per_sample_results.append(record)
            cp_scores.append(res["context_precision"])
            cr_scores.append(res["context_recall"])
            f_scores.append(res["faithfulness"])

        mean_cp = round(float(np.mean(cp_scores)), 4) if cp_scores else 0.0
        mean_cr = round(float(np.mean(cr_scores)), 4) if cr_scores else 0.0
        mean_f = round(float(np.mean(f_scores)), 4) if f_scores else 0.0

        return {
            "summary": {
                "context_precision": mean_cp,
                "context_recall": mean_cr,
                "faithfulness": mean_f,
                "total_evaluated_questions": len(samples)
            },
            "per_sample_results": per_sample_results
        }
