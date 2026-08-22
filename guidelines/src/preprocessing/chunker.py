"""Structure-aware token chunker with exact page and section provenance."""
import hashlib
import re
from typing import List, Dict, Any, Optional, Set, Tuple
from dataclasses import dataclass, field
from src.data_loader.pdf_loader import LoadedPDF, PageData
from src.data_loader.markdown_loader import LoadedMarkdown, MarkdownSection
from src.preprocessing.text_cleaner import TextCleaner
from src.utils.logger import logger

@dataclass
class DocumentChunk:
    chunk_id: str
    text: str
    source: str
    document_name: str
    pipeline: str
    page_start: Optional[int] = None
    page_end: Optional[int] = None
    pages: List[int] = field(default_factory=list)
    section: Optional[str] = None
    token_count: int = 0
    character_count: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "text": self.text,
            "source": self.source,
            "document_name": self.document_name,
            "pipeline": self.pipeline,
            "page_start": self.page_start,
            "page_end": self.page_end,
            "pages": self.pages,
            "section": self.section,
            "token_count": self.token_count,
            "character_count": self.character_count,
            "metadata": self.metadata
        }

class DocumentChunker:
    """Chunks documents into token-bounded blocks while retaining metadata and section boundaries."""

    def __init__(self, target_chunk_tokens: int = 512, overlap_tokens: int = 64, min_chunk_tokens: int = 50):
        self.target_chunk_tokens = target_chunk_tokens
        self.overlap_tokens = overlap_tokens
        self.min_chunk_tokens = min_chunk_tokens
        
        # Tokenizer fallback: use tiktoken if available, else standard word ratio estimator
        try:
            import tiktoken
            self._tokenizer = tiktoken.get_encoding("cl100k_base")
            self._count_tokens = lambda text: len(self._tokenizer.encode(text))
        except Exception:
            # Approx 1 token ~= 4 characters / 0.75 words
            self._count_tokens = lambda text: max(1, int(len(text.split()) * 1.3))

    def count_tokens(self, text: str) -> int:
        return self._count_tokens(text)

    def generate_chunk_id(self, text: str, prefix: str, index: int) -> str:
        content_hash = hashlib.md5(text.encode('utf-8')).hexdigest()[:8]
        return f"{prefix}_chunk_{index:04d}_{content_hash}"

    def chunk_pdf(self, loaded_pdf: LoadedPDF) -> List[DocumentChunk]:
        """Chunks a multi-page PDF into structured DocumentChunks."""
        chunks: List[DocumentChunk] = []
        
        # Build global paragraph stream with page tracking
        paragraphs, page_offsets = self._build_pdf_paragraph_stream(loaded_pdf.pages)
        
        current_paragraphs: List[Dict[str, Any]] = []
        current_tokens = 0
        current_pages: Set[int] = set()
        chunk_idx = 0

        def commit_chunk(overlap_paras: Optional[List[Dict[str, Any]]] = None):
            nonlocal chunk_idx, current_paragraphs, current_tokens, current_pages
            if not current_paragraphs:
                return

            chunk_text = "\n\n".join(p["text"] for p in current_paragraphs).strip()
            if not chunk_text:
                return

            tok_count = self.count_tokens(chunk_text)
            if tok_count < self.min_chunk_tokens and chunks:
                # Append to previous chunk if too tiny
                prev = chunks[-1]
                merged_text = f"{prev.text}\n\n{chunk_text}"
                prev.text = merged_text
                prev.character_count = len(merged_text)
                prev.token_count = self.count_tokens(merged_text)
                prev.pages = sorted(list(set(prev.pages + list(current_pages))))
                prev.page_end = max(prev.pages) if prev.pages else prev.page_end
                current_paragraphs = []
                current_tokens = 0
                current_pages = set()
                return

            sorted_pages = sorted(list(current_pages))
            p_start = sorted_pages[0] if sorted_pages else None
            p_end = sorted_pages[-1] if sorted_pages else None

            chunk = DocumentChunk(
                chunk_id=self.generate_chunk_id(chunk_text, loaded_pdf.document_id, chunk_idx),
                text=chunk_text,
                source=loaded_pdf.source,
                document_name=loaded_pdf.document_name,
                pipeline="pdf",
                page_start=p_start,
                page_end=p_end,
                pages=sorted_pages,
                section=current_paragraphs[0].get("section"),
                token_count=tok_count,
                character_count=len(chunk_text),
                metadata={
                    "total_pages": loaded_pdf.total_pages,
                    "file_path": loaded_pdf.file_path,
                }
            )
            chunks.append(chunk)
            chunk_idx += 1

            current_paragraphs = []
            current_tokens = 0
            current_pages = set()

            if overlap_paras:
                for op in overlap_paras:
                    current_paragraphs.append(op)
                    current_tokens += op["tokens"]
                    current_pages.update(op["pages"])

        for p in paragraphs:
            p_tok = p["tokens"]
            
            # If a single paragraph is larger than target chunk tokens, split it by sentences
            if p_tok > self.target_chunk_tokens:
                sub_sentences = self._split_large_paragraph(p)
                for s in sub_sentences:
                    if current_tokens + s["tokens"] > self.target_chunk_tokens and current_tokens >= self.min_chunk_tokens:
                        # Collect overlap
                        overlap = self._compute_overlap(current_paragraphs)
                        commit_chunk(overlap_paras=overlap)
                    
                    current_paragraphs.append(s)
                    current_tokens += s["tokens"]
                    current_pages.update(s["pages"])
            else:
                if current_tokens + p_tok > self.target_chunk_tokens and current_tokens >= self.min_chunk_tokens:
                    overlap = self._compute_overlap(current_paragraphs)
                    commit_chunk(overlap_paras=overlap)

                current_paragraphs.append(p)
                current_tokens += p_tok
                current_pages.update(p["pages"])

        if current_paragraphs:
            commit_chunk()

        logger.info(f"Generated {len(chunks)} chunks for PDF '{loaded_pdf.document_name}'")
        return chunks

    def chunk_markdown(self, loaded_md: LoadedMarkdown) -> List[DocumentChunk]:
        """Chunks a Markdown file preserving section structures."""
        chunks: List[DocumentChunk] = []
        chunk_idx = 0

        for sec in loaded_md.sections:
            cleaned_content = TextCleaner.clean_markdown_text(sec.content)
            if not cleaned_content:
                continue

            sec_tokens = self.count_tokens(cleaned_content)
            
            # If section fits within target chunk size, make it a single cohesive chunk
            if sec_tokens <= self.target_chunk_tokens:
                chunk = DocumentChunk(
                    chunk_id=self.generate_chunk_id(cleaned_content, loaded_md.document_id, chunk_idx),
                    text=cleaned_content,
                    source=loaded_md.source,
                    document_name=loaded_md.document_name,
                    pipeline="markdown",
                    section=sec.heading,
                    token_count=sec_tokens,
                    character_count=len(cleaned_content),
                    metadata={
                        "section_id": sec.section_id,
                        "heading": sec.heading,
                        "file_path": loaded_md.file_path
                    }
                )
                chunks.append(chunk)
                chunk_idx += 1
            else:
                # Split large section into paragraphs
                raw_paras = [p.strip() for p in cleaned_content.split("\n\n") if p.strip()]
                current_paras: List[str] = []
                current_tokens = 0

                def commit_md_subchunk():
                    nonlocal chunk_idx, current_paras, current_tokens
                    if not current_paras:
                        return
                    sub_text = f"### {sec.heading}\n\n" + "\n\n".join(current_paras)
                    tok_count = self.count_tokens(sub_text)
                    chunk = DocumentChunk(
                        chunk_id=self.generate_chunk_id(sub_text, loaded_md.document_id, chunk_idx),
                        text=sub_text,
                        source=loaded_md.source,
                        document_name=loaded_md.document_name,
                        pipeline="markdown",
                        section=sec.heading,
                        token_count=tok_count,
                        character_count=len(sub_text),
                        metadata={
                            "section_id": sec.section_id,
                            "heading": sec.heading,
                            "file_path": loaded_md.file_path
                        }
                    )
                    chunks.append(chunk)
                    chunk_idx += 1
                    current_paras = []
                    current_tokens = 0

                for p in raw_paras:
                    p_tok = self.count_tokens(p)
                    if current_tokens + p_tok > self.target_chunk_tokens and current_tokens >= self.min_chunk_tokens:
                        commit_md_subchunk()
                    current_paras.append(p)
                    current_tokens += p_tok

                if current_paras:
                    commit_md_subchunk()

        logger.info(f"Generated {len(chunks)} chunks for Markdown '{loaded_md.document_name}'")
        return chunks

    def _build_pdf_paragraph_stream(self, pages: List[PageData]) -> Tuple[List[Dict[str, Any]], List[Tuple[int, int, int]]]:
        """Builds contiguous paragraphs across pages with exact character offset tracking."""
        full_text = ""
        page_offsets = []

        for p in pages:
            cleaned_page = TextCleaner.clean_pdf_text(p.text)
            start_off = len(full_text)
            full_text += cleaned_page + "\n\n"
            end_off = len(full_text)
            page_offsets.append((p.page_number, start_off, end_off))

        paragraphs = []
        # Split on double newlines
        for match in re.finditer(r'(?:[^\n]+\n?)+', full_text):
            raw_p = match.group(0).strip()
            if not raw_p:
                continue

            start_pos = match.start()
            end_pos = match.end()

            # Find contributing pages
            p_pages = [
                pg_num for pg_num, pg_start, pg_end in page_offsets
                if (start_pos < pg_end and end_pos > pg_start)
            ]

            tok_count = self.count_tokens(raw_p)
            paragraphs.append({
                "text": raw_p,
                "start_pos": start_pos,
                "end_pos": end_pos,
                "pages": p_pages,
                "tokens": tok_count,
                "section": self._detect_section_title(raw_p)
            })

        return paragraphs, page_offsets

    def _split_large_paragraph(self, p: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Splits a large paragraph by sentence boundaries while keeping page metadata."""
        sentences = []
        # Regex for sentence boundaries
        for match in re.finditer(r'[^.!?]+(?:[.!?]+|$)', p["text"]):
            s_text = match.group(0).strip()
            if not s_text:
                continue
            sentences.append({
                "text": s_text,
                "pages": p["pages"],
                "tokens": self.count_tokens(s_text),
                "section": p["section"]
            })
        return sentences

    def _compute_overlap(self, current_paras: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Selects trailing paragraphs/sentences to maintain target overlap."""
        overlap = []
        accumulated = 0
        for p in reversed(current_paras):
            if accumulated + p["tokens"] <= self.overlap_tokens:
                overlap.insert(0, p)
                accumulated += p["tokens"]
            else:
                break
        return overlap

    def _detect_section_title(self, text: str) -> Optional[str]:
        """Detects if a paragraph starts with a guideline section heading."""
        m = re.match(r'^(\d+(?:\.\d+)*\s+[A-Z][A-Za-z0-9\s,\-—]+)', text)
        if m:
            return m.group(1).strip()
        return None
