"""Load slides from (almost) anything, one image per page, in the original order.

Everything is turned into a PDF first, because a PDF keeps every slide as its
own page exactly as the author made it, whatever program made the file:

  .pdf                         -> used directly (Canva, Keynote, Word, ... can all export PDF)
  .pptx .ppt .odp .key .docx   -> converted by Microsoft PowerPoint (Windows) or LibreOffice
  Google Slides link           -> downloaded as PDF (link must be "Anyone with the link")
  Canva link                   -> not possible without login: Share > Download > PDF instead
  image / folder of images     -> one image = one slide (sorted by name: 1.png, 2.png, ...)
"""
import hashlib
import os
import re
import shutil
import subprocess
import tempfile
import urllib.request

import cv2
import fitz  # PyMuPDF
import numpy as np

from common import imread

IMAGE_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".webp")
OFFICE_EXT = (".pptx", ".ppt", ".pps", ".ppsx", ".odp", ".key", ".docx", ".doc")
SUPPORTED = (".pdf",) + OFFICE_EXT + IMAGE_EXT
CACHE = os.path.join(tempfile.gettempdir(), "hand_slides_cache")


def fit(img, W, H):
    """Scale to fit W x H keeping the aspect ratio, centred on black."""
    h, w = img.shape[:2]
    s = min(W / w, H / h)
    nw, nh = max(1, int(w * s)), max(1, int(h * s))
    img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    canvas = np.zeros((H, W, 3), np.uint8)
    x, y = (W - nw) // 2, (H - nh) // 2
    canvas[y:y + nh, x:x + nw] = img
    return canvas


def natural_key(name):
    """slide2.png before slide10.png"""
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]


# ---------------------------------------------------------------- converters
def _cache_path(key):
    os.makedirs(CACHE, exist_ok=True)
    return os.path.join(CACHE, hashlib.md5(key.encode()).hexdigest() + ".pdf")


def google_slides_to_pdf(url):
    m = re.search(r"/presentation/d/([\w-]+)", url)
    if not m:
        raise ValueError("Not a Google Slides link.")
    out = _cache_path(url)
    try:
        urllib.request.urlretrieve(
            f"https://docs.google.com/presentation/d/{m.group(1)}/export/pdf", out)
    except Exception as e:
        raise ValueError("Could not download. Set sharing to 'Anyone with the link', "
                         f"or use File > Download > PDF. ({e})")
    with open(out, "rb") as f:
        if f.read(4) != b"%PDF":
            raise ValueError("Google returned a login page - set sharing to "
                             "'Anyone with the link' or download the PDF yourself.")
    return out


def _powerpoint_to_pdf(src, out):
    import win32com.client  # pip install pywin32 ; needs Microsoft PowerPoint
    app = win32com.client.Dispatch("PowerPoint.Application")
    pres = app.Presentations.Open(os.path.abspath(src), ReadOnly=True, WithWindow=False)
    try:
        pres.SaveAs(os.path.abspath(out), 32)  # 32 = ppSaveAsPDF
    finally:
        pres.Close()


def _find_soffice():
    for c in [shutil.which("soffice"), shutil.which("libreoffice"),
              r"C:\Program Files\LibreOffice\program\soffice.exe",
              r"C:\Program Files (x86)\LibreOffice\program\soffice.exe",
              "/Applications/LibreOffice.app/Contents/MacOS/soffice"]:
        if c and os.path.exists(c):
            return c
    return None


def _libreoffice_to_pdf(src, out):
    soffice = _find_soffice()
    if not soffice:
        raise RuntimeError("LibreOffice not found")
    tmp = tempfile.mkdtemp()
    subprocess.run([soffice, "--headless", "--convert-to", "pdf", "--outdir", tmp,
                    os.path.abspath(src)], check=True, timeout=180,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    made = os.path.join(tmp, os.path.splitext(os.path.basename(src))[0] + ".pdf")
    if not os.path.exists(made):
        raise RuntimeError("LibreOffice did not produce a PDF")
    shutil.move(made, out)


def office_to_pdf(src):
    st = os.stat(src)
    out = _cache_path(f"{os.path.abspath(src)}|{st.st_size}|{st.st_mtime}")
    if os.path.exists(out):
        return out
    errors = []
    for convert in (_powerpoint_to_pdf, _libreoffice_to_pdf):
        try:
            convert(src, out)
            if os.path.exists(out):
                return out
        except Exception as e:
            errors.append(f"{convert.__name__}: {e}")
    raise ValueError("Could not convert this file. Install Microsoft PowerPoint or the free "
                     "LibreOffice (libreoffice.org), or export it as PDF yourself.\n"
                     + "\n".join(errors))


# ---------------------------------------------------------------- loading
def load_pdf(path, W, H):
    slides = []
    with fitz.open(path) as doc:
        for page in doc:
            zoom = min(W / page.rect.width, H / page.rect.height)
            pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
            img = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, pix.n)
            slides.append(fit(cv2.cvtColor(img, cv2.COLOR_RGB2BGR), W, H))
    return slides


def load_slides(path, W, H):
    """Returns a list of W x H BGR images, slide 1 first."""
    low = path.lower()
    if low.startswith("http"):
        if "docs.google.com/presentation" in low:
            return load_pdf(google_slides_to_pdf(path), W, H)
        raise ValueError("Only Google Slides links can be opened directly. "
                         "For Canva / others: download as PDF and open the file.")
    if os.path.isdir(path):
        files = sorted((f for f in os.listdir(path) if f.lower().endswith(IMAGE_EXT)),
                       key=natural_key)
        slides = [fit(imread(os.path.join(path, f)), W, H) for f in files]
    elif low.endswith(".pdf"):
        slides = load_pdf(path, W, H)
    elif low.endswith(OFFICE_EXT):
        slides = load_pdf(office_to_pdf(path), W, H)
    elif low.endswith(IMAGE_EXT):
        slides = [fit(imread(path), W, H)]
    else:
        raise ValueError(f"Unsupported file type: {path}")
    if not slides:
        raise ValueError("No slides found.")
    return slides


def export_pdf(images, out_path):
    """Save slides (with drawings) as a PDF."""
    doc = fitz.open()
    for img in images:
        h, w = img.shape[:2]
        ok, png = cv2.imencode(".png", img)
        page = doc.new_page(width=w, height=h)
        page.insert_image(page.rect, stream=png.tobytes())
    doc.save(out_path)
    doc.close()
