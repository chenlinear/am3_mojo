"""Some sources have no TeX, only a PDF file. This module reads the text of a
PDF page, so that a check can compare a transcription with the page that it
cites.

The text of a PDF page is a row of characters without the layout of the
formulas. The text of a scan comes from character recognition. So a check can
read a number, a sentence or an equation number from a page. It cannot read
the form of a fraction, an exponent or a root.
"""

import functools, logging, re, unicodedata

import latex

# The PDF has other characters than a keyboard for these.
DASHES = dict.fromkeys(map(ord, "−–—‐‑"), "-")
REMOVED = dict.fromkeys(map(ord, "­​"))


@functools.cache
def _pages(name):
    path = latex.PAPERS / name
    if not path.exists():
        return None
    # pypdf is imported here, because the unit tests import the derivation
    # modules and do not need it.
    import pypdf

    # pypdf warns about the damaged tables of old scans, which it repairs.
    logging.getLogger("pypdf").setLevel(logging.ERROR)
    return pypdf.PdfReader(path).pages


@functools.cache
def page_text(name, page, first=1):
    """`page` is the number that the source prints on the page, and `first` is
    the printed number of the first page of the file. So a module cites a
    page as its README does."""
    pages = _pages(name)
    if pages is None:
        return None
    index = page - first
    if not 0 <= index < len(pages):
        raise IndexError(
            f"{name} has the pages {first} to {first + len(pages) - 1}, "
            f"not {page}"
        )
    return pages[index].extract_text() or ""


def flat(text):
    """Line breaks, ligatures and the kinds of dashes differ between a PDF
    and a transcription, so the comparison leaves them out."""
    text = unicodedata.normalize("NFKC", text).translate(DASHES)
    return re.sub(r"\s+", "", text.translate(REMOVED))


def missing(name, page, *snippets, first=1):
    text = page_text(name, page, first)
    if text is None:
        return None
    text = flat(text)
    return [s for s in snippets if flat(s) not in text]
