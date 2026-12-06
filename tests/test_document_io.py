"""Isolated worst/middle/best case tests for multi-format CV extraction (`document_io.py`)."""
from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

from career_agent.document_io import extract_cv_text


def _make_docx(path: Path, text: str) -> None:
    xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body><w:p><w:r><w:t>{text}</w:t></w:r></w:p></w:body>"
        "</w:document>"
    )
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("word/document.xml", xml)


def _make_odt(path: Path, text: str) -> None:
    xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<office:document-content '
        'xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" '
        'xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0">'
        f"<office:body><office:text><text:p>{text}</text:p></office:text></office:body>"
        "</office:document-content>"
    )
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("content.xml", xml)


@pytest.mark.worst_case
def test_document_io_rejects_legacy_doc_corrupt_zip_and_missing_file(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        extract_cv_text(tmp_path / "missing.docx")

    doc_file = tmp_path / "old.doc"
    doc_file.write_bytes(b"binary-doc")
    with pytest.raises(ValueError, match=r"\.doc"):
        extract_cv_text(doc_file)

    bad_docx = tmp_path / "corrupt.docx"
    bad_docx.write_bytes(b"not-a-zip")
    with pytest.raises(ValueError, match="corrompu"):
        extract_cv_text(bad_docx)

    unsupported = tmp_path / "cv.xyz"
    unsupported.write_text("hello", encoding="utf-8")
    with pytest.raises(ValueError, match="Format CV non supporté"):
        extract_cv_text(unsupported)


@pytest.mark.middle_case
def test_document_io_extracts_docx_odt_rtf_and_html(tmp_path: Path):
    docx_path = tmp_path / "cv.docx"
    _make_docx(docx_path, "Experience: Python and SQL pipelines")
    assert "Python and SQL pipelines" in extract_cv_text(docx_path)

    odt_path = tmp_path / "cv.odt"
    _make_odt(odt_path, "Competences: Excel, Power BI, Docker")
    assert "Excel, Power BI, Docker" in extract_cv_text(odt_path)

    rtf_path = tmp_path / "cv.rtf"
    rtf_path.write_bytes(rb"{\rtf1\ansi{\fonttbl\f0 Arial;}Python Developer\par SQL & Git}")
    rtf_text = extract_cv_text(rtf_path)
    assert "Python Developer" in rtf_text
    assert "SQL & Git" in rtf_text

    html_path = tmp_path / "cv.html"
    html_path.write_text(
        "<html><head><style>body{}</style></head><body><h1>Alice</h1><p>Data Analyst - Python</p></body></html>",
        encoding="utf-8",
    )
    html_text = extract_cv_text(html_path)
    assert "Alice" in html_text
    assert "Data Analyst - Python" in html_text
    assert "body{}" not in html_text


@pytest.mark.best_case
def test_document_io_extracts_pdf_and_txt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    txt_path = tmp_path / "cv.txt"
    txt_path.write_text("2024-2026: Analytics Engineer (dbt, SQL)", encoding="utf-8")
    assert "Analytics Engineer" in extract_cv_text(txt_path)

    class _DummyPage:
        def extract_text(self) -> str:
            return "Jane Doe - Data Engineer (Python, Spark)"

    class _DummyPdfReader:
        def __init__(self, _path: str):
            self.pages = [_DummyPage()]

    monkeypatch.setattr("career_agent.document_io.PdfReader", _DummyPdfReader)
    monkeypatch.setattr("career_agent.document_io.PYPDF_AVAILABLE", True)

    pdf_path = tmp_path / "cv.pdf"
    pdf_path.write_bytes(b"%PDF-1.4 dummy")
    assert "Jane Doe - Data Engineer" in extract_cv_text(pdf_path)
