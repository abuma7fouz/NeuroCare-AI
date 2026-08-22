"""Unified RAG Evaluation Engine running all 3 core metrics."""
import numpy as np
from typing import List, Dict, Any, Optional
from src.evaluation.context_precision import ContextPrecisionMetric
from src.evaluation.context_recall import ContextRecallMetric
from src.evaluation.faithfulness import FaithfulnessMetric
from src.utils.logger import logger

class RAGEvaluator:
    """Evaluates RAG experiment results against ground-truth dataset across 3 metrics."""

    def __init__(self):
        self.context_precision_metric = ContextPrecisionMetric()
        self.context_recall_metric = ContextRecallMetric()
        self.faithfulness_metric = FaithfulnessMetric()

    def evaluate_sample(
        self,
        question: str,
        retrieved_chunks: List[Dict[str, Any]],
        generated_answer: str,
        reference_contexts: List[str],
        reference_answer: str
    ) -> Dict[str, Any]:
        """Evaluates a single RAG inference sample across all 3 metrics."""
        # 1. Context Precision
        cp_res = self.context_precision_metric.calculate(
            retrieved_chunks=retrieved_chunks,
            reference_contexts=reference_contexts,
            reference_answer=reference_answer,
            question=question
        )

        # 2. Context Recall
        cr_res = self.context_recall_metric.calculate(
            retrieved_chunks=retrieved_chunks,
            reference_contexts=reference_contexts,
            reference_answer=reference_answer,
            question=question
        )

        # 3. Faithfulness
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
                "context_precision_details": cp_res,
                "context_recall_details": cr_res,
                "faithfulness_details": f_res
            }
        }

    def evaluate_experiment(
        self,
        experiment_samples: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Evaluates all samples for an experiment and aggregates metric means and statistics."""
        per_sample_results = []
        cp_scores = []
        cr_scores = []
        f_scores = []

        for sample in experiment_samples:
            eval_res = self.evaluate_sample(
                question=sample["question"],
                retrieved_chunks=sample["retrieved_chunks"],
                generated_answer=sample["generated_answer"],
                reference_contexts=sample.get("reference_contexts", []),
                reference_answer=sample.get("reference_answer", "")
            )

            sample_record = {
                "id": sample.get("id"),
                "question": sample["question"],
                "generated_answer": sample["generated_answer"],
                "reference_answer": sample.get("reference_answer", ""),
                "metrics": {
                    "context_precision": eval_res["context_precision"],
                    "context_recall": eval_res["context_recall"],
                    "faithfulness": eval_res["faithfulness"]
                },
                "retrieval_latency_ms": sample.get("retrieval_latency_ms", 0.0),
                "generation_latency_ms": sample.get("generation_latency_ms", 0.0),
                "top_chunks": [
                    {
                        "chunk_id": c.get("chunk_id"),
                        "score": c.get("score"),
                        "document_name": c.get("document_name"),
                        "pages": c.get("pages", [])
                    }
                    for c in sample.get("retrieved_chunks", [])
                ],
                "details": eval_res["details"]
            }
            per_sample_results.append(sample_record)
            cp_scores.append(eval_res["context_precision"])
            cr_scores.append(eval_res["context_recall"])
            f_scores.append(eval_res["faithfulness"])

        mean_cp = round(float(np.mean(cp_scores)), 4) if cp_scores else 0.0
        mean_cr = round(float(np.mean(cr_scores)), 4) if cr_scores else 0.0
        mean_f = round(float(np.mean(f_scores)), 4) if f_scores else 0.0

        return {
            "summary": {
                "context_precision": mean_cp,
                "context_recall": mean_cr,
                "faithfulness": mean_f,
                "total_evaluated_questions": len(experiment_samples)
            },
            "per_sample_results": per_sample_results
        }
