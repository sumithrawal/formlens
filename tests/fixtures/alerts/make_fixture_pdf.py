"""Regenerate tests/fixtures/alerts/nsq_sample.pdf (synthetic; products and makers are invented).

    .venv/bin/python tests/fixtures/alerts/make_fixture_pdf.py

It reproduces the layout problems seen in the real CDSCO PDFs: a title with the month, a
header whose text wraps, a section-title row, a batch number that wraps inside its cell, an
entry that spills onto an extra row and onto the next page (table without a header), two
batches in one cell, and a scanned (image-only) last page.
"""
from pathlib import Path

import pymupdf

OUT = Path(__file__).with_name("nsq_sample.pdf")
COLS = [30, 110, 70, 60, 60, 120, 90, 80]                       # widths, sum 620 < 842 landscape
HEADER = ["S.No", "Product/Drug\nName", "Batch No.", "Manufact\nuring\nDate", "Expiry\nDate",
          "Manufactured By", "NSQ Result", "Reported by\nCDSCO\nLaboratory"]
PAGE1 = [
    ["A. CDL", "", "", "", "", "", "", ""],                        # section title row
    ["1.", "Examplol Tablets IP\n(Examfine 5)", "SCF/24/004\n9", "05/2024", "04/2026",
     "M/s. Sample Pharma Pvt.\nLtd., Baddi (H.P.)", "Assay of\nExamplol", "CDL, Kolkata"],
    ["2.", "Testamide Injection", "B.no:\nTST1480C,\nTST-1480B", "Apr-24", "Mar-26",
     "M/s. Demo Labs, Pune", "Sterility", "CDL, Mumbai"],
    ["3.", "Placebin Syrup", "Not Mentioned", "12-09-2024", "11-09-\n2026",
     "M/s. Fictive Remedies", "Description", "CDL, Kolkata"],
    ["4.", "Mockacillin Capsules", "MCK-221", "01/2025", "12/2026",
     "M/s. Invented Healthcare,", "Dissolution", "CDL, Chennai"],
]
PAGE2 = [  # no header: continues the table; first row finishes entry 4's address
    ["", "", "", "", "", "Plot 7, Nowhere Estate", "", ""],
    ["5.", "", "QQ 2510 A", "Jun/2025", "May--2027", "M/s. Sample Pharma", "Assay", "CDL, Kolkata"],
]


def table(page: pymupdf.Page, rows: list[list[str]], top: float, row_h: float = 46) -> None:
    x0 = 40
    for r, row in enumerate(rows):
        y = top + r * row_h
        x = x0
        for w, text in zip(COLS, row):
            rect = pymupdf.Rect(x, y, x + w, y + row_h)
            page.draw_rect(rect, color=(0, 0, 0), width=0.6)
            if text:
                page.insert_textbox(rect + (2, 2, -2, -2), text, fontsize=7)
            x += w


def main() -> None:
    doc = pymupdf.open()
    p1 = doc.new_page(width=842, height=595)
    p1.insert_text((40, 40), "NOT OF STANDARD QUALITY (NSQ) ALERT FOR THE MONTH OF JUNE-2025", fontsize=11)
    p1.insert_text((40, 58), "Synthetic test fixture: every product and manufacturer here is invented.", fontsize=8)
    table(p1, [HEADER] + PAGE1, top=70)
    p2 = doc.new_page(width=842, height=595)
    table(p2, PAGE2, top=40)
    # Page 3: a scan. Render a text page to an image and place only the image.
    tmp = pymupdf.open()
    t = tmp.new_page(width=595, height=842)
    t.insert_text((60, 100), "NOTICE: alerts are now published on the portal.", fontsize=14)
    pix = t.get_pixmap(dpi=100)
    p3 = doc.new_page(width=595, height=842)
    p3.insert_image(p3.rect, pixmap=pix)
    doc.save(OUT, garbage=4, deflate=True)
    print(OUT, OUT.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
