import re
from typing import Optional, List

class TextCleaner:
    """Preprocesses and normalizes raw text while strictly preserving clinical numbers, dosages, and symbols."""

    @staticmethod
    def clean_pdf_text(text: str) -> str:
        """Cleans extracted PDF text."""
        if not text:
            return ""

        # Remove null bytes or weird unprintable characters
        text = text.replace('\x00', '')

        # Fix hyphenated words split across lines: e.g. "thrombo-\nlysis" -> "thrombolysis"
        # Only when split word consists of lowercase letters to avoid destroying hyphenated terms like "T2*-weighted" or "anti-Xa"
        text = re.sub(r'([a-z])-\n([a-z])', r'\1\2', text)

        # Replace carriage returns
        text = text.replace('\r\n', '\n').replace('\r', '\n')

        # Remove repetitive header/footer artifacts common in AHA journal PDFs
        # e.g. "Stroke\nStroke is available at www.ahajournals.org/journal/str"
        text = re.sub(r'Stroke\s+Stroke is available at www\.ahajournals\.org[^\n]*\n?', '', text, flags=re.IGNORECASE)
        text = re.sub(r'DOI:\s*10\.1161/STR\.[0-9a-zA-Z]+\n?', '', text)

        # Normalize irregular multiple horizontal spaces/tabs (preserve newlines)
        text = re.sub(r'[ \t]+', ' ', text)

        # Normalize more than 2 consecutive newlines into 2
        text = re.sub(r'\n{3,}', '\n\n', text)

        return text.strip()

    @staticmethod
    def clean_markdown_text(text: str) -> str:
        """Cleans markdown text preserving structural symbols, tables, and headers."""
        if not text:
            return ""

        text = text.replace('\x00', '')
        text = text.replace('\r\n', '\n').replace('\r', '\n')

        # Clean multiple horizontal whitespace but leave indentation/table layout clean
        lines = [re.sub(r'[ \t]+', ' ', line.rstrip()) for line in text.split('\n')]
        cleaned_text = '\n'.join(lines)
        cleaned_text = re.sub(r'\n{3,}', '\n\n', cleaned_text)

        return cleaned_text.strip()
