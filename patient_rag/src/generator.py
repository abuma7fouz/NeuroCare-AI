"""
Generator Module for Patient RAG.
Produces grounded clinical answers strictly from retrieved patient context using FLAN-T5-base.
"""
import os
import time
import torch
from typing import List, Dict, Any, Optional
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, AutoModelForCausalLM

# Enforce OpenMP duplicate runtime fix on Windows if needed
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


class PatientRAGGenerator:
    """Generates grounded clinical answers strictly from retrieved context."""

    SYSTEM_INSTRUCTION = (
        "You are an expert clinical records assistant. Answer the medical question factually, "
        "accurately, and concisely based ONLY on the provided patient context below.\n"
        "If the specific condition, treatment, or fact asked about is NOT explicitly mentioned in the context, reply with: "
        "'I do not have sufficient information in the provided context to answer this question.'\n"
        "Do not guess or substitute other unrelated medications or conditions."
    )

    def __init__(
        self,
        model_name: str = "google/flan-t5-base",
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        do_sample: bool = False,
        device: str = "cuda"
    ):
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.do_sample = do_sample
        self.device = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
        self._load_model()

    def _load_model(self) -> None:
        """Loads tokenizer and seq2seq / causal model."""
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

    def build_prompt(self, question: str, retrieved_chunks: List[Dict[str, Any]]) -> str:
        """Constructs prompt with labeled patient context chunks."""
        context_blocks = []
        for idx, chunk in enumerate(retrieved_chunks, start=1):
            pid = chunk.get("patient_id", "")
            pname = chunk.get("patient_name", "")
            src = chunk.get("source_file", "")
            sec = chunk.get("section", "")
            header = f"[Context {idx} - Patient {pid} ({pname}) | Source: {src} | Section: {sec}]"
            context_blocks.append(f"{header}\n{chunk.get('text', '')}")

        combined_context = "\n\n".join(context_blocks) if context_blocks else "No context available."

        prompt = (
            f"{self.SYSTEM_INSTRUCTION}\n\n"
            f"Context:\n{combined_context}\n\n"
            f"Question: {question}\n"
            f"Answer:"
        )
        return prompt

    def generate(self, question: str, retrieved_chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Generates answer strictly grounded in retrieved chunks."""
        prompt = self.build_prompt(question, retrieved_chunks)
        start_time = time.perf_counter()

        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048).to(self.device)

        with torch.no_grad():
            gen_kwargs = {
                "max_new_tokens": self.max_new_tokens,
                "do_sample": self.do_sample,
                "repetition_penalty": 1.2,
                "no_repeat_ngram_size": 3
            }
            if self.do_sample and self.temperature > 0.0:
                gen_kwargs["temperature"] = self.temperature

            outputs = self.model.generate(**inputs, **gen_kwargs)

        if self.is_seq2seq:
            generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
        else:
            generated_text = self.tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()

        latency_ms = (time.perf_counter() - start_time) * 1000.0

        return {
            "question": question,
            "generated_answer": generated_text,
            "prompt": prompt,
            "generation_latency_ms": round(latency_ms, 2)
        }
