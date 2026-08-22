"""Context Recall metric implementation for RAG retrieval coverage evaluation."""
import re
from typing import List, Dict, Any, Optional

class ContextRecallMetric:
    """Calculates Context Recall measuring whether retrieved chunks cover reference statements."""

    def __init__(self, coverage_threshold: float = 0.50):
        self.coverage_threshold = coverage_threshold

    def calculate(
        self,
        retrieved_chunks: List[Dict[str, Any]],
        reference_contexts: List[str],
        reference_answer: str,
        question: str
    ) -> Dict[str, Any]:
        """Calculates Context Recall in [0.0, 1.0].

        Returns:
            Dict with score, total reference statements, and covered statements count.
        """
        # Deconstruct reference into atomic statements / clauses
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
        """Splits reference contexts and reference answer into distinct factual clauses."""
        raw_sources = reference_contexts if reference_contexts else [reference_answer]
        statements = []

        for text in raw_sources:
            # Split by period, semicolon, or bullet points
            clauses = re.split(r'(?:\. |\; |\n- |\n\d+\. )', text)
            for c in clauses:
                cleaned = c.strip(" .-;\n\t")
                if len(cleaned.split()) >= 4:  # meaningful clause
                    statements.append(cleaned)

        if not statements and reference_answer:
            statements.append(reference_answer.strip())

        return statements

    def _is_statement_covered(self, statement: str, context_text: str) -> bool:
        """Checks if a reference statement's key informational content exists in retrieved context."""
        stmt_clean = re.sub(r'[^a-z0-9]', '', statement.lower())
        context_clean = re.sub(r'[^a-z0-9]', '', context_text.lower())

        if stmt_clean in context_clean:
            return True

        stmt_tokens = set(re.findall(r'\b[a-z0-9\.\%\-\/]{3,}\b', statement.lower()))
        context_tokens = set(re.findall(r'\b[a-z0-9\.\%\-\/]{3,}\b', context_text.lower()))

        stopwords = {'with', 'from', 'that', 'this', 'have', 'were', 'been', 'which', 'their', 'about', 'these', 'could', 'should', 'would', 'other'}
        informative_tokens = stmt_tokens - stopwords

        if not informative_tokens:
            return True

        overlap = informative_tokens.intersection(context_tokens)
        overlap_ratio = len(overlap) / len(informative_tokens)

        # Check numbers specifically (crucial for medical guidelines)
        stmt_numbers = set(re.findall(r'\b\d+(?:\.\d+)?%?\b', statement))
        context_numbers = set(re.findall(r'\b\d+(?:\.\d+)?%?\b', context_text))
        
        numbers_match = stmt_numbers.issubset(context_numbers) if stmt_numbers else True

        if numbers_match and overlap_ratio >= self.coverage_threshold:
            return True

        if overlap_ratio >= 0.70:
            return True

        return False
