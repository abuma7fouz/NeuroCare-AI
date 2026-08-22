"""PDF document loader with page tracking and metadata extraction."""
from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
import pypdf
from src.utils.logger import logger

@dataclass
class PageData:
    page_number: int
    text: str
    document_name: str
    source: str
    file_path: str

@dataclass
class LoadedPDF:
    document_id: str
    document_name: str
    source: str
    file_path: str
    total_pages: int
    pages: List[PageData]

class PDFLoader:
    """Loads PDF documents page by page using pypdf and extracts metadata."""

    def __init__(self, data_dir: Optional[str] = None):
        self.data_dir = Path(data_dir) if data_dir else Path(".")

    def load_pdf(self, file_path: str | Path, source_override: Optional[str] = None) -> LoadedPDF:
        """Loads a single PDF file and extracts text page-by-page."""
        path = Path(file_path)
        if not path.is_absolute():
            path = (self.data_dir / path).resolve()

        if not path.exists():
            raise FileNotFoundError(f"PDF file not found at: {path}")

        doc_name = path.stem
        source = source_override or self._detect_source(path)
        logger.info(f"Loading PDF: {path.name} (Source: {source})")

        reader = pypdf.PdfReader(str(path))
        total_pages = len(reader.pages)
        pages: List[PageData] = []

        for idx, page in enumerate(reader.pages):
            page_num = idx + 1
            text = page.extract_text() or ""
            pages.append(
                PageData(
                    page_number=page_num,
                    text=text,
                    document_name=doc_name,
                    source=source,
                    file_path=str(path)
                )
            )

        doc_id = f"doc_pdf_{doc_name[:30]}"
        logger.info(f"Loaded {total_pages} pages from {path.name}")
        return LoadedPDF(
            document_id=doc_id,
            document_name=doc_name,
            source=source,
            file_path=str(path),
            total_pages=total_pages,
            pages=pages
        )

    def _detect_source(self, path: Path) -> str:
        """Heuristic source detection from filename and initial metadata."""
        name_lower = path.name.lower()
        if "greenberg" in name_lower or "intracerebral" in name_lower or "ich" in name_lower:
            return "AHA/ASA 2022 Spontaneous ICH Guideline"
        elif "prabhakaran" in name_lower or "ischemic" in name_lower or "ais" in name_lower:
            return "AHA/ASA 2026 Acute Ischemic Stroke Guideline"
        return f"AHA/ASA Guideline ({path.stem})"
