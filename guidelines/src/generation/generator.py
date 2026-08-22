"""RAG generation module with strict context grounding and latency tracking."""
import time
import os
import re
from typing import List, Dict, Any, Optional
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, AutoModelForCausalLM

from src.utils.logger import logger

class RAGGenerator:
    """Generates grounded clinical answers strictly from retrieved context using an LLM."""

    SYSTEM_INSTRUCTION = (
        "You are an expert clinical guideline assistant. Answer the medical question accurately, "
        "factually, and concisely based ONLY on the provided context below.\n"
        "If the context does not contain enough information to answer the question, state: "
        "'I do not have sufficient information in the provided context to answer this question.'\n"
        "Do not make unsupported claims or speculate."
    )

    def __init__(
        self,
        model_name: str = "google/flan-t5-base",
        max_new_tokens: int = 256,
        device: str = "cuda"
    ):
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.device = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
        self._load_model()

    def _load_model(self) -> None:
        """Loads generation model and tokenizer."""
        logger.info(f"Loading generator model '{self.model_name}' on device '{self.device}'...")
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            
            if "t5" in self.model_name.lower() or "bart" in self.model_name.lower():
                self.model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name).to(self.device)
                self.is_seq2seq = True
            else:
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.model_name,
                    torch_dtype=torch.float16 if self.device == "cuda" else torch.float32
                ).to(self.device)
                self.is_seq2seq = False

            self.model.eval()
            logger.info(f"Generator model '{self.model_name}' loaded successfully on {self.device}.")
        except Exception as e:
            logger.error(f"Failed to load generator model '{self.model_name}': {e}")
            raise

    def build_prompt(self, question: str, retrieved_chunks: List[Dict[str, Any]]) -> str:
        """Constructs a consistent prompt from retrieved chunks and user question."""
        context_parts = []
        for idx, chunk in enumerate(retrieved_chunks, start=1):
            src = chunk.get("source", "Unknown Source")
            pages = chunk.get("pages", [])
            page_str = f" (Pages: {pages})" if pages else ""
            sec = f" [{chunk.get('section')}]" if chunk.get("section") else ""
            header = f"[Context {idx} - {src}{sec}{page_str}]"
            context_parts.append(f"{header}\n{chunk.get('text', '')}")

        combined_context = "\n\n".join(context_parts) if context_parts else "No context available."
        
        prompt = (
            f"{self.SYSTEM_INSTRUCTION}\n\n"
            f"Context:\n{combined_context}\n\n"
            f"Question: {question}\n"
            f"Answer:"
        )
        return prompt

    def generate(self, question: str, retrieved_chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Generates answer for question and context, recording generation latency."""
        prompt = self.build_prompt(question, retrieved_chunks)
        
        start_time = time.perf_counter()
        
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048).to(self.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,  # Greedy deterministic decoding
                temperature=None,
                top_p=None
            )
            
        if self.is_seq2seq:
            generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
        else:
            # Decode causal output removing prompt
            generated_text = self.tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()

        latency_ms = (time.perf_counter() - start_time) * 1000.0

        return {
            "question": question,
            "generated_answer": generated_text,
            "prompt": prompt,
            "generation_latency_ms": round(latency_ms, 2)
        }
