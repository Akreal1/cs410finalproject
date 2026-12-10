import pytest
from fpdf import FPDF

from leasechecker.ingest import clean, find_headers, load_lease

RAW = """RESIDENTIAL LEASE

1. RENT
Tenant shall pay rent on the first
day of each month.

Page 1 of 2

2. SUBLETTING. Tenant shall not sub-
let the premises.
NO PETS
TENANT WAIVES THE RIGHT TO A JURY TRIAL.
"""


def headers_in(text):
    return [text[a:b] for a, b in find_headers(text)]


def test_clean_joins_wrapped_lines_and_drops_page_numbers():
    text = clean(RAW)
    assert "on the first day of each month." in text
    assert "sublet the premises" in text
    assert "Page 1" not in text


def test_headers_are_found_without_catching_fine_print():
    headers = headers_in(clean(RAW))
    assert "RESIDENTIAL LEASE" in headers
    assert "1. RENT" in headers
    assert "SUBLETTING." in headers
    assert not any("PETS" in header or "WAIVES" in header for header in headers)


def test_load_txt(tmp_path):
    path = tmp_path / "lease.txt"
    path.write_text(RAW)
    assert load_lease(path) == clean(RAW)


def test_load_pdf(tmp_path):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=12)
    pdf.multi_cell(0, 8, "1. Tenant shall pay a late fee of $50.")
    path = tmp_path / "lease.pdf"
    pdf.output(str(path))
    assert "late fee of $50" in load_lease(path)


def test_empty_pdf_is_rejected(tmp_path):
    pdf = FPDF()
    pdf.add_page()
    path = tmp_path / "scan.pdf"
    pdf.output(str(path))
    with pytest.raises(ValueError):
        load_lease(path)


def test_unknown_file_type(tmp_path):
    with pytest.raises(ValueError):
        load_lease(tmp_path / "lease.docx")


def test_title_case_inline_headers():
    text = "1. Roommate Assignment. Management assigns roommates.\n2. Tenant shall pay rent.\n3. No Pets. None."
    assert headers_in(text) == ["Roommate Assignment."]
