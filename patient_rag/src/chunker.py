"""
Clinical Section-Aware Chunker for Patient Records.
Preserves patient provenance (patient_id, source_file, source_type, section, chunk_id).
"""
import re
import json
from dataclasses import dataclass, asdict
from typing import List, Dict, Any, Optional
from src.loader import LoadedDocument


@dataclass
class PatientChunk:
    chunk_id: str
    patient_id: str
    patient_name: str
    source_file: str
    source_type: str
    section: str
    text: str
    char_count: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class PatientChunker:
    """Chunks patient clinical documents while preserving clinical boundaries and metadata."""

    # Common clinical section header regex
    SECTION_HEADER_PATTERN = re.compile(
        r'^(CHIEF COMPLAINT|HISTORY OF PRESENT ILLNESS|PAST MEDICAL HISTORY|MEDICATIONS|ALLERGIES|FAMILY HISTORY|SOCIAL HISTORY|FUNCTIONAL STATUS|PREVIOUS NEUROLOGICAL EVENTS|PREVIOUS IMAGING|CRITICAL NOTE[^\n:]*|Current Medications|Previous Medications|Assessment Date|Examiner|MMSE Score|Clock Drawing Test|Functional Assessment|Caregiver Report|Impression|Previous Assessment|Risk factors[^\n:]*):?',
        re.MULTILINE | re.IGNORECASE
    )

    def __init__(self, max_chunk_size: int = 800, chunk_overlap: int = 100, include_header: bool = True):
        self.max_chunk_size = max_chunk_size
        self.chunk_overlap = chunk_overlap
        self.include_header = include_header

    def chunk_document(self, doc: LoadedDocument) -> List[PatientChunk]:
        """Dispatches chunking based on source_type."""
        if doc.source_type == "medical_history":
            return self._chunk_medical_history(doc)
        elif doc.source_type == "clinical_timeline":
            return self._chunk_timeline(doc)
        elif doc.source_type == "medication_history":
            return self._chunk_medication_history(doc)
        elif doc.source_type == "alzheimer_assessment":
            return self._chunk_alzheimer_assessment(doc)
        elif doc.source_type in ["stroke_history", "neurological_events"]:
            return self._chunk_neurological_events(doc)
        elif doc.source_type == "patient_profile":
            return self._chunk_profile(doc)
        else:
            return self._chunk_generic(doc)

    def _format_chunk(self, doc: LoadedDocument, section: str, text: str, chunk_index: int) -> PatientChunk:
        """Formats chunk with patient provenance header."""
        clean_text = text.strip()
        if self.include_header:
            header = f"[Patient: {doc.patient_id} - {doc.patient_name} | File: {doc.source_file} | Section: {section}]"
            full_text = f"{header}\n{clean_text}"
        else:
            full_text = clean_text

        chunk_id = f"{doc.patient_id}_{doc.source_type}_{section.lower().replace(' ', '_')}_{chunk_index:03d}"
        # Sanitize chunk_id
        chunk_id = re.sub(r'[^a-zA-Z0-9_\-]', '', chunk_id)

        return PatientChunk(
            chunk_id=chunk_id,
            patient_id=doc.patient_id,
            patient_name=doc.patient_name,
            source_file=doc.source_file,
            source_type=doc.source_type,
            section=section,
            text=full_text,
            char_count=len(full_text)
        )

    def _chunk_medical_history(self, doc: LoadedDocument) -> List[PatientChunk]:
        """Splits medical_history.txt by clinical headings."""
        raw = doc.raw_content
        chunks: List[PatientChunk] = []

        # Find section positions
        matches = list(self.SECTION_HEADER_PATTERN.finditer(raw))
        if not matches:
            return self._chunk_generic(doc)

        # Header / demographics before first matched section
        first_start = matches[0].start()
        header_text = raw[:first_start].strip()
        if header_text:
            chunks.append(self._format_chunk(doc, "DEMOGRAPHICS_HEADER", header_text, len(chunks) + 1))

        for i, match in enumerate(matches):
            section_name = match.group(1).upper()
            start_pos = match.start()
            end_pos = matches[i + 1].start() if i + 1 < len(matches) else len(raw)
            section_content = raw[start_pos:end_pos].strip()

            if len(section_content) <= self.max_chunk_size:
                chunks.append(self._format_chunk(doc, section_name, section_content, len(chunks) + 1))
            else:
                # Split large section into sub-chunks
                sub_chunks = self._split_text_with_overlap(section_content, self.max_chunk_size, self.chunk_overlap)
                for sub_idx, sub_text in enumerate(sub_chunks, start=1):
                    sec_label = f"{section_name}_PART_{sub_idx}"
                    chunks.append(self._format_chunk(doc, sec_label, sub_text, len(chunks) + 1))

        return chunks

    def _chunk_timeline(self, doc: LoadedDocument) -> List[PatientChunk]:
        """Splits timeline into historical baseline events vs acute ED admission events."""
        lines = [line.strip() for line in doc.raw_content.split("\n") if line.strip()]
        chunks: List[PatientChunk] = []

        # Separate header, historical progression, and acute day events
        header_lines = []
        historical_lines = []
        acute_lines = []

        for line in lines:
            if line.startswith("SYNTHETIC") or line.startswith("==="):
                header_lines.append(line)
            elif re.match(r'^\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}', line) or "ED arrival" in line or "Acute onset" in line:
                acute_lines.append(line)
            elif re.match(r'^\d{4}-\d{2}-\d{2}', line):
                historical_lines.append(line)
            else:
                historical_lines.append(line)

        if historical_lines:
            hist_text = "\n".join(historical_lines)
            chunks.append(self._format_chunk(doc, "CHRONOLOGICAL_HISTORY", hist_text, len(chunks) + 1))

        if acute_lines:
            acute_text = "\n".join(acute_lines)
            chunks.append(self._format_chunk(doc, "ACUTE_PRESENTATION_TIMELINE", acute_text, len(chunks) + 1))

        if not chunks:
            chunks.append(self._format_chunk(doc, "CLINICAL_TIMELINE", doc.raw_content, 1))

        return chunks

    def _chunk_medication_history(self, doc: LoadedDocument) -> List[PatientChunk]:
        """Splits medication history into active and discontinued medication lists."""
        raw = doc.raw_content
        chunks: List[PatientChunk] = []

        curr_match = re.search(r'Current Medications[^\n]*\n(.*?)(?=Previous Medications|$)', raw, re.DOTALL | re.IGNORECASE)
        prev_match = re.search(r'Previous Medications[^\n]*\n(.*)', raw, re.DOTALL | re.IGNORECASE)

        if curr_match and curr_match.group(1).strip():
            chunks.append(self._format_chunk(
                doc, "CURRENT_MEDICATIONS",
                f"Current Medications:\n{curr_match.group(1).strip()}",
                len(chunks) + 1
            ))

        if prev_match and prev_match.group(1).strip():
            chunks.append(self._format_chunk(
                doc, "PREVIOUS_MEDICATIONS_HISTORY",
                f"Previous Medications (Discontinued/Uptitrated):\n{prev_match.group(1).strip()}",
                len(chunks) + 1
            ))

        if not chunks:
            chunks.append(self._format_chunk(doc, "MEDICATION_REGIMEN", raw, 1))

        return chunks

    def _chunk_alzheimer_assessment(self, doc: LoadedDocument) -> List[PatientChunk]:
        """Splits MMSE cognitive exam sub-scores, ADL ratings, and caregiver reports."""
        raw = doc.raw_content
        chunks: List[PatientChunk] = []

        # Find clinical blocks
        blocks = re.split(r'\n(?=[A-Z][A-Za-z\s\(\)]+:)', raw)
        combined_scores = []
        combined_report = []

        for b in blocks:
            b_strip = b.strip()
            if not b_strip:
                continue
            if any(k in b_strip for k in ["MMSE Score", "Clock Drawing", "Functional Assessment", "Assessment Date"]):
                combined_scores.append(b_strip)
            else:
                combined_report.append(b_strip)

        if combined_scores:
            chunks.append(self._format_chunk(
                doc, "COGNITIVE_AND_FUNCTIONAL_SCORES",
                "\n\n".join(combined_scores),
                len(chunks) + 1
            ))

        if combined_report:
            chunks.append(self._format_chunk(
                doc, "CLINICAL_IMPRESSION_AND_CAREGIVER_REPORT",
                "\n\n".join(combined_report),
                len(chunks) + 1
            ))

        if not chunks:
            chunks.append(self._format_chunk(doc, "ALZHEIMER_ASSESSMENT", raw, 1))

        return chunks

    def _chunk_neurological_events(self, doc: LoadedDocument) -> List[PatientChunk]:
        """Chunks neurological events and risk factors."""
        raw = doc.raw_content
        return [self._format_chunk(doc, "NEUROLOGICAL_AND_STROKE_PROFILE", raw, 1)]

    def _chunk_profile(self, doc: LoadedDocument) -> List[PatientChunk]:
        """Chunks structured patient profile."""
        return [self._format_chunk(doc, "DEMOGRAPHIC_AND_CLINICAL_PROFILE", doc.raw_content, 1)]

    def _chunk_generic(self, doc: LoadedDocument) -> List[PatientChunk]:
        """Fallback generic chunker with overlap."""
        chunks: List[PatientChunk] = []
        sub_texts = self._split_text_with_overlap(doc.raw_content, self.max_chunk_size, self.chunk_overlap)
        for i, st in enumerate(sub_texts, start=1):
            chunks.append(self._format_chunk(doc, f"SECTION_{i}", st, i))
        return chunks

    @staticmethod
    def _split_text_with_overlap(text: str, chunk_size: int, overlap: int) -> List[str]:
        """Splits long text into overlapping chunks cleanly on word/paragraph boundaries."""
        if len(text) <= chunk_size:
            return [text]

        paragraphs = text.split("\n\n")
        chunks = []
        current_chunk = ""

        for p in paragraphs:
            p_strip = p.strip()
            if not p_strip:
                continue
            if not current_chunk:
                current_chunk = p_strip
            elif len(current_chunk) + len(p_strip) + 2 <= chunk_size:
                current_chunk += "\n\n" + p_strip
            else:
                chunks.append(current_chunk)
                # Keep tail overlap
                overlap_text = current_chunk[-overlap:] if len(current_chunk) > overlap else current_chunk
                current_chunk = overlap_text + "\n\n" + p_strip

        if current_chunk:
            chunks.append(current_chunk)

        return chunks

    def process_all_documents(self, documents: List[LoadedDocument]) -> List[PatientChunk]:
        """Processes all documents into chunks."""
        all_chunks: List[PatientChunk] = []
        for doc in documents:
            doc_chunks = self.chunk_document(doc)
            all_chunks.extend(doc_chunks)
        return all_chunks
