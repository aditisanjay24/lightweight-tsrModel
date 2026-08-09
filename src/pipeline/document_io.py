"""Resolve pipeline inputs: images, folders, and PDF pages."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, List, Union

import cv2
import numpy as np

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


@dataclass(frozen=True)
class DocumentPage:
    """One raster page to process."""

    source_path: Path
    page_index: int
    stem: str
    image: np.ndarray

    @property
    def label(self) -> str:
        if self.page_index == 0:
            return self.stem
        return f"{self.stem}_page{self.page_index + 1}"


def _read_image(path: Path) -> np.ndarray:
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(f"Could not read image: {path.resolve()}")
    return image


def _pdf_pages_pdfium(path: Path, dpi: int) -> List[np.ndarray]:
    try:
        import pypdfium2 as pdfium
    except ImportError as exc:
        raise ImportError(
            "PDF input requires pypdfium2. Install with: pip install pypdfium2"
        ) from exc

    scale = dpi / 72.0
    doc = pdfium.PdfDocument(str(path))
    pages: List[np.ndarray] = []
    try:
        for i in range(len(doc)):
            page = doc[i]
            bitmap = page.render(scale=scale)
            pil_image = bitmap.to_pil()
            rgb = np.array(pil_image.convert("RGB"))
            pages.append(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    finally:
        doc.close()
    return pages


def _pdf_pages_pymupdf(path: Path, dpi: int) -> List[np.ndarray]:
    try:
        import fitz
    except ImportError as exc:
        raise ImportError(
            "PDF input requires pymupdf. Install with: pip install pymupdf"
        ) from exc

    doc = fitz.open(str(path))
    pages: List[np.ndarray] = []
    try:
        zoom = dpi / 72.0
        matrix = fitz.Matrix(zoom, zoom)
        for page in doc:
            pix = page.get_pixmap(matrix=matrix, alpha=False)
            rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
                pix.height, pix.width, pix.n
            )
            pages.append(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    finally:
        doc.close()
    return pages


def load_pdf_pages(path: Path, dpi: int = 150) -> List[np.ndarray]:
    """Rasterize PDF pages to BGR images."""
    try:
        return _pdf_pages_pdfium(path, dpi)
    except ImportError:
        return _pdf_pages_pymupdf(path, dpi)


def iter_document_pages(
    path: Union[str, Path],
    *,
    pdf_dpi: int = 150,
) -> Iterator[DocumentPage]:
    """Yield raster pages from an image file, PDF, or folder of images."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Input not found: {path.resolve()}")

    if path.is_dir():
        for child in sorted(path.iterdir()):
            if child.suffix.lower() in IMAGE_EXTS:
                yield DocumentPage(
                    source_path=child,
                    page_index=0,
                    stem=child.stem,
                    image=_read_image(child),
                )
        return

    suffix = path.suffix.lower()
    if suffix == ".pdf":
        for page_index, image in enumerate(load_pdf_pages(path, dpi=pdf_dpi)):
            yield DocumentPage(
                source_path=path,
                page_index=page_index,
                stem=path.stem,
                image=image,
            )
        return

    if suffix in IMAGE_EXTS:
        yield DocumentPage(
            source_path=path,
            page_index=0,
            stem=path.stem,
            image=_read_image(path),
        )
        return

    raise ValueError(
        f"Unsupported input type: {path.suffix}. "
        f"Use an image ({', '.join(sorted(IMAGE_EXTS))}), PDF, or folder."
    )


def save_page_image(page: DocumentPage, out_dir: Path) -> Path:
    """Optionally persist a rasterized page for debugging."""
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{page.label}.png"
    cv2.imwrite(str(out_path), page.image)
    return out_path
