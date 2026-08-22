"""Markdown document loader with section and metadata extraction."""
import re
from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
from src.utils.logger import logger

@dataclass
class MarkdownSection:
    section_id: str
    heading: str
    content: str
    metadata: Dict[str, Any]

@dataclass
class LoadedMarkdown:
    document_id: str
    document_name: str
    source: str
    file_path: str
    raw_content: str
    sections: List[MarkdownSection]

class MarkdownLoader:
    """Loads Markdown guideline files and extracts structural sections and frontmatter."""

    def __init__(self, base_dir: Optional[str] = None):
        self.base_dir = Path(base_dir) if base_dir else Path(".")

    def load_markdown(self, file_path: str | Path, source_override: Optional[str] = None) -> LoadedMarkdown:
        """Loads a Markdown file, extracts YAML metadata blocks and markdown sections."""
        path = Path(file_path)
        if not path.is_absolute():
            path = (self.base_dir / path).resolve()

        if not path.exists():
            raise FileNotFoundError(f"Markdown file not found at: {path}")

        logger.info(f"Loading Markdown file: {path.name}")
        with open(path, "r", encoding="utf-8") as f:
            content = f.read()

        doc_name = path.stem
        source = source_override or "Combined Stroke Guidelines (AHA/ASA 2022/2026 Extracts)"
        
        # Parse sections separated by markdown headings
        sections = self._parse_sections(content)
        doc_id = f"doc_md_{doc_name[:30]}"

        logger.info(f"Loaded Markdown with {len(sections)} structural sections from {path.name}")
        return LoadedMarkdown(
            document_id=doc_id,
            document_name=doc_name,
            source=source,
            file_path=str(path),
            raw_content=content,
            sections=sections
        )

    def _parse_sections(self, content: str) -> List[MarkdownSection]:
        """Parses markdown content into hierarchical sections."""
        sections: List[MarkdownSection] = []
        
        # Split by level 1 or 2 headers: # Header or ## Header
        pattern = re.compile(r'(^#{1,3}\s+[^\n]+)', re.MULTILINE)
        splits = pattern.split(content)

        # Handle headerless preamble if present
        current_heading = "Preamble / Metadata"
        idx = 0
        if splits and not splits[0].startswith("#"):
            preamble_text = splits[0].strip()
            if preamble_text:
                sections.append(
                    MarkdownSection(
                        section_id=f"md_sec_{idx}",
                        heading=current_heading,
                        content=preamble_text,
                        metadata={"type": "preamble"}
                    )
                )
                idx += 1
            splits = splits[1:]

        for i in range(0, len(splits), 2):
            if i + 1 < len(splits):
                heading = splits[i].strip()
                body = splits[i + 1].strip()
                full_block = f"{heading}\n\n{body}"
                sections.append(
                    MarkdownSection(
                        section_id=f"md_sec_{idx}",
                        heading=heading.lstrip("#").strip(),
                        content=full_block,
                        metadata={"heading_raw": heading}
                    )
                )
                idx += 1
            elif i < len(splits):
                heading = splits[i].strip()
                if heading:
                    sections.append(
                        MarkdownSection(
                            section_id=f"md_sec_{idx}",
                            heading=heading.lstrip("#").strip(),
                            content=heading,
                            metadata={"heading_raw": heading}
                        )
                    )
                    idx += 1

        return sections
