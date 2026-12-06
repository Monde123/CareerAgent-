"""Multi-format CV text extraction (.pdf, .docx, .odt, .rtf, .html, .txt, .md) with safety bounds."""
from __future__ import annotations

import html
import re
import zipfile
from html.parser import HTMLParser
from pathlib import Path
from typing import List
from xml.etree import ElementTree as ET

try:
    from pypdf import PdfReader
    PYPDF_AVAILABLE = True
except ImportError:  # pragma: no cover
    PdfReader = None  # type: ignore[assignment]
    PYPDF_AVAILABLE = False

SUPPORTED_CV_EXTENSIONS = {".txt", ".md", ".pdf", ".docx", ".odt", ".rtf", ".html", ".htm"}
DEFAULT_MAX_FILE_BYTES = 5_000_000
DEFAULT_MAX_XML_BYTES = 5_000_000
DEFAULT_MAX_CHARS = 50_000

_RTF_HEX_RE = re.compile(r"\\'([0-9a-fA-F]{2})")
_RTF_STAR_DEST_RE = re.compile(r"\{\\\*[a-zA-Z]+[^}]*\}")
_RTF_CTRL_RE = re.compile(r"\\[a-zA-Z]+-?\d* ?")


class _HTMLTextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._parts: List[str] = []

    def handle_starttag(self, tag: str, attrs: list) -> None:
        if tag.lower() in {"script", "style", "noscript"}:
            self._skip_depth += 1
        elif tag.lower() in {"p", "br", "li", "div", "h1", "h2", "h3", "h4", "tr"}:
            self._parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in {"script", "style", "noscript"} and self._skip_depth > 0:
            self._skip_depth -= 1

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0 and data:
            self._parts.append(data)

    def get_text(self) -> str:
        raw = html.unescape("".join(self._parts))
        lines = [" ".join(line.split()) for line in raw.splitlines()]
        return "\n".join(line for line in lines if line)


def _read_zip_xml(path: Path, inner_name: str, *, max_xml_bytes: int) -> ET.Element:
    try:
        with zipfile.ZipFile(path, "r") as zf:
            if inner_name not in zf.namelist():
                raise ValueError(f"Archive invalide ({path.name}) : '{inner_name}' introuvable.")
            info = zf.getinfo(inner_name)
            if info.file_size > max_xml_bytes:
                raise ValueError(
                    f"Contenu XML de '{path.name}' trop volumineux (> {max_xml_bytes} octets)."
                )
            data = zf.read(inner_name)
            if len(data) > max_xml_bytes:
                raise ValueError(
                    f"Contenu décompressé de '{path.name}' trop volumineux (> {max_xml_bytes} octets)."
                )
    except zipfile.BadZipFile as exc:
        raise ValueError(f"Fichier corrompu ou archive invalide : {path.name}") from exc

    return ET.fromstring(data)


def _extract_docx(path: Path, *, max_xml_bytes: int) -> str:
    root = _read_zip_xml(path, "word/document.xml", max_xml_bytes=max_xml_bytes)
    paragraphs: List[str] = []
    for elem in root.iter():
        if elem.tag.endswith("}p"):
            texts = [t.text for t in elem.iter() if t.tag.endswith("}t") and t.text]
            line = "".join(texts).strip()
            if line:
                paragraphs.append(line)
    return "\n".join(paragraphs)


def _extract_odt(path: Path, *, max_xml_bytes: int) -> str:
    root = _read_zip_xml(path, "content.xml", max_xml_bytes=max_xml_bytes)
    paragraphs: List[str] = []
    for elem in root.iter():
        if elem.tag.endswith("}p") or elem.tag.endswith("}h"):
            text = "".join(elem.itertext()).strip()
            if text:
                paragraphs.append(text)
    return "\n".join(paragraphs)


def _extract_pdf(path: Path) -> str:
    if not PYPDF_AVAILABLE or PdfReader is None:
        raise RuntimeError(
            "Le support PDF nécessite 'pypdf'. Installe-le avec : pip install pypdf"
        )
    try:
        reader = PdfReader(str(path))
        pages: List[str] = []
        for page in reader.pages:
            txt = (page.extract_text() or "").strip()
            if txt:
                pages.append(txt)
    except Exception as exc:
        raise ValueError(f"Impossible de lire le fichier PDF '{path.name}' : {exc}") from exc
    joined = "\n".join(pages).strip()
    if not joined:
        raise ValueError(
            f"Aucun texte extractible trouvé dans '{path.name}' (PDF scanné/image sans couche texte)."
        )
    return joined


def _extract_rtf(raw_bytes: bytes) -> str:
    text = raw_bytes.decode("latin-1", errors="replace")
    text = _RTF_HEX_RE.sub(lambda m: bytes.fromhex(m.group(1)).decode("latin-1", errors="replace"), text)
    text = text.replace("\\par", "\n").replace("\\line", "\n").replace("\\tab", "\t")
    # Remove header/font/color groups like {\fonttbl ...} without stripping the outer {\rtf1 ...} body
    for group_kw in ("fonttbl", "colortbl", "stylesheet", "info", "pict"):
        text = re.sub(rf"\{{\\?{group_kw}[^{{}}]*\}}", " ", text)
    text = _RTF_STAR_DEST_RE.sub(" ", text)
    text = _RTF_CTRL_RE.sub("", text)
    text = text.replace("{", "").replace("}", "")
    lines = [" ".join(line.split()) for line in text.splitlines()]
    return "\n".join(line for line in lines if line)


def _extract_html(raw_text: str) -> str:
    parser = _HTMLTextExtractor()
    parser.feed(raw_text)
    parser.close()
    return parser.get_text()


def extract_cv_text(
    raw_input: str | Path,
    *,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
    max_chars: int = DEFAULT_MAX_CHARS,
) -> str:
    """Read a CV from a file path (.pdf, .docx, .odt, .rtf, .html, .txt, .md) or raw pasted text."""
    if isinstance(raw_input, Path):
        path = raw_input
        is_path_candidate = True
    else:
        candidate = str(raw_input or "").strip()
        if not candidate:
            return ""
        path = Path(candidate)
        is_path_candidate = path.is_file()

    if not is_path_candidate:
        text = str(raw_input).strip()
        if len(text) > max_chars:
            raise ValueError(f"cv_text dépasse la limite de {max_chars} caractères ({len(text)} reçus).")
        return text

    if not path.is_file():
        raise FileNotFoundError(f"Fichier CV introuvable : {path}")
    if path.stat().st_size > max_file_bytes:
        raise ValueError(f"Fichier CV trop volumineux (> {max_file_bytes} octets).")

    ext = path.suffix.lower()
    if ext == ".doc":
        raise ValueError(
            "Le format binaire .doc (Word 97-2003) n'est pas supporté directement ; "
            "enregistre-le en .docx, .odt ou .pdf."
        )

    if ext in {".txt", ".md", ""}:
        extracted = path.read_text(encoding="utf-8")
    elif ext == ".docx":
        extracted = _extract_docx(path, max_xml_bytes=DEFAULT_MAX_XML_BYTES)
    elif ext == ".odt":
        extracted = _extract_odt(path, max_xml_bytes=DEFAULT_MAX_XML_BYTES)
    elif ext == ".pdf":
        extracted = _extract_pdf(path)
    elif ext in {".html", ".htm"}:
        extracted = _extract_html(path.read_text(encoding="utf-8", errors="replace"))
    elif ext == ".rtf":
        extracted = _extract_rtf(path.read_bytes())
    else:
        raise ValueError(
            f"Format CV non supporté ({ext}). Formats acceptés : {sorted(SUPPORTED_CV_EXTENSIONS)}"
        )

    cleaned = extracted.strip()
    if not cleaned:
        raise ValueError(f"Le fichier CV '{path.name}' est vide après extraction.")
    if len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars]
    return cleaned
