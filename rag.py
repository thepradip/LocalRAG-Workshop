from functools import lru_cache
from pathlib import Path
import json
import os
import re
from threading import Lock
import shutil
import subprocess

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer
from docx import Document
from docx.table import Table
from PIL import Image, ImageOps, ImageSequence
from pypdf import PdfReader
from tokenizers import Tokenizer


MODEL_ID = "FrontiersMind/EmbeddingNandi-150M"
MODEL_DIR = Path(os.getenv("NANDI_DIR", Path(__file__).resolve().parent / "data/EmbeddingNandi-150M"))
_inference_lock = Lock()


@lru_cache(maxsize=1)
def tokenizer():
    return Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))


@lru_cache(maxsize=1)
def encoder():
    options = dict(local_files_only=True, trust_remote_code=True)
    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR), **options)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = AutoModel.from_pretrained(str(MODEL_DIR), dtype=torch.float32, **options).eval().to(device)
    prompts = json.loads((MODEL_DIR / "config_sentence_transformers.json").read_text())["prompts"]
    return tok, model, prompts


@torch.inference_mode()
def embed(texts, role="document"):
    with _inference_lock:
        tok, model, prompts = encoder()
        result = np.empty((len(texts), model.config.hidden_size), dtype=np.float32)
        # Batch similar lengths together and bound padded input on the local GPU.
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        start = 0
        while start < len(order):
            ids = order[start:start+16]
            while True:
                inputs = tok([prompts[role] + texts[i] for i in ids], padding=True, return_tensors="pt")
                if inputs.input_ids.numel() <= 4096 or len(ids) == 1:
                    break
                ids = ids[:len(ids)//2]
            inputs = inputs.to(model.device)
            hidden = model(**inputs).last_hidden_state
            mask = inputs.attention_mask.unsqueeze(-1)
            vectors = torch.nn.functional.normalize((hidden * mask).sum(1) / mask.sum(1), dim=-1)
            result[ids] = vectors.cpu().numpy()
            start += len(ids)
        return result


def chunks(text, size=200, overlap=32):
    # Slice by original character offsets to preserve punctuation and source text.
    encoding = tokenizer().encode(text, add_special_tokens=False)
    offsets = encoding.offsets
    start = 0
    while start < len(offsets):
        end = min(start + size, len(offsets))
        yield text[offsets[start][0]:offsets[end - 1][1]]
        if end == len(offsets):
            break
        start = end - overlap


def document_windows(passages):
    # Short documents get one vector. Long books retain searchable windows through the last page.
    text = "\n\n".join(passages)
    return list(chunks(text, size=2048, overlap=128))


SHORT_TXT_TOKENS = 512
WHOLE_FILE = "Whole file"


def is_short_text(text):
    return len(tokenizer().encode(text, add_special_tokens=False).ids) <= SHORT_TXT_TOKENS


SCAN_FORMATS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
DOCUMENT_FORMATS = SCAN_FORMATS | {".pdf", ".doc", ".docx", ".txt", ".md"}


def ocr(image_path):
    if not shutil.which("tesseract"):
        raise ValueError("Install Tesseract to read scanned pages.")
    return subprocess.check_output(
        ["tesseract", str(image_path), "stdout", "-l", os.getenv("OCR_LANG", "eng")],
        stderr=subprocess.PIPE, timeout=90,
    ).decode("utf-8")


def extract(path, suffix, filename):
    title = Path(filename).stem
    if suffix in SCAN_FORMATS:
        with Image.open(path) as scan:
            for n, frame in enumerate(ImageSequence.Iterator(scan), 1):
                image_path = path.parent / "ocr.png"
                ImageOps.exif_transpose(frame).convert("RGB").save(image_path)
                yield title, f"Page {n}", ocr(image_path)
        return
    if suffix in (".doc", ".docx") and shutil.which("soffice"):
        # Each conversion gets a private profile so concurrent imports cannot collide.
        subprocess.run(["soffice", f"-env:UserInstallation={(path.parent / 'profile').as_uri()}",
                        "--headless", "--convert-to", "pdf", "--outdir", str(path.parent), str(path)],
                       capture_output=True, check=True, timeout=120)
        path = path.with_suffix(".pdf")
        suffix = ".pdf"
    if suffix == ".pdf":
        reader = PdfReader(path)
        if reader.is_encrypted and not reader.decrypt(""):
            raise ValueError("Unlock the PDF before importing it.")
        title = (reader.metadata.title if reader.metadata else None) or title
        for n, page in enumerate(reader.pages, 1):
            text = page.extract_text() or ""
            # A selectable page number or header can overlay a scanned page.
            short_overlay = len(text.split()) < 20 and bool(page.images.keys())
            if not text.strip() or short_overlay:
                if not all(shutil.which(cmd) for cmd in ("pdftoppm", "tesseract")):
                    raise ValueError("Image-only pages require Poppler and Tesseract.")
                prefix = path.parent / "ocr"
                subprocess.run(["pdftoppm", "-f", str(n), "-l", str(n), "-singlefile", "-scale-to", "2200",
                                "-gray", "-png", str(path), str(prefix)], check=True, timeout=90)
                recognized = ocr(prefix.with_suffix(".png"))
                if len(recognized.strip()) > len(text.strip()):
                    text = recognized
            yield title, f"Page {n}", text
    elif suffix == ".docx":
        doc = Document(path)
        title = doc.core_properties.title or title
        section, lines, first = "", [], 1
        for n, block in enumerate(doc.iter_inner_content(), 1):
            if isinstance(block, Table):
                lines.extend(" | ".join(cell.text for cell in row.cells) for row in block.rows)
                continue
            if block.style and block.style.name.startswith("Heading"):
                if lines:
                    yield title, f"{section or 'Document'} · block {first}", "\n".join(lines)
                section, lines, first = block.text, [], n
            lines.append(block.text)
        if lines:
            yield title, f"{section or 'Document'} · block {first}", "\n".join(lines)
    else:
        if suffix == ".doc":
            if not shutil.which("antiword"):
                raise ValueError("Install antiword to read legacy .doc files.")
            text = subprocess.check_output(["antiword", str(path)], timeout=60).decode("utf-8", "replace")
        else:
            raw = path.read_bytes()
            encoding = "utf-16" if raw.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
            text = raw.decode(encoding).replace("\r\n", "\n").replace("\r", "\n")
        if suffix == ".txt" and is_short_text(text.strip()):
            yield title, WHOLE_FILE, text.strip()
            return
        if suffix in (".md", ".txt"):
            yield title, "", text
            return
        for n, paragraph in enumerate(text.split("\n\n"), 1):
            yield title, f"Paragraph {n}", paragraph


def structure_blocks(text):
    """Yield (kind, heading, first line, last line, text) in source order."""
    lines = text.splitlines()
    heading = ""
    index = 0
    while index < len(lines):
        start = index
        line = lines[index].strip()
        index += 1
        if not line:
            continue
        fence = re.match(r"^(`{3,}|~{3,})", line)
        if fence:
            marker = fence.group(1)
            while index < len(lines):
                closing = lines[index].strip()
                index += 1
                if closing.startswith(marker) and not closing.strip(marker[0]):
                    break
            kind = "code"
        elif is_heading(line):
            heading = line.lstrip("# ").strip()
            kind = "heading"
        else:
            kind = line_kind(line)
            while index < len(lines):
                nxt = lines[index].strip()
                if not nxt or line_kind(nxt) != kind or is_boundary(nxt):
                    break
                index += 1
        yield kind, heading, start + 1, index, "\n".join(lines[start:index])


def is_heading(line):
    return bool(re.match(r"^#{1,6}\s+\S", line) or
                (line.isupper() and 2 <= len(line.split()) <= 12 and len(line) <= 90
                 and line_kind(line) == "prose"))


def is_boundary(line):
    return is_heading(line) or re.match(r"^(?:`{3,}|~{3,})", line)


def line_kind(line):
    if line.count("|") >= 2 or "\t" in line:
        return "table"
    if re.match(r"^(?:[-*+]\s+|\d+[.)]\s+)", line):
        return "list"
    return "prose"


def adaptive_passages(loc, text):
    if loc == WHOLE_FILE:
        yield loc, text
        return
    def tokens(value):
        return len(tokenizer().encode(value, add_special_tokens=False).ids)

    def location(heading, start, end):
        parts = [loc] if loc else []
        if heading and heading not in parts:
            parts.append(heading)
        if not loc:
            parts.append(f"Lines {start}–{end}" if start != end else f"Line {start}")
        return " · ".join(parts)

    pending = ""
    last_heading = None
    first = last = 0
    for kind, heading, start, end, block in structure_blocks(text):
        joinable = kind in ("heading", "prose", "list")
        if pending and (kind == "heading" or not joinable or heading != last_heading or
                        tokens(pending + "\n\n" + block) > 320):
            yield location(last_heading, first, last), pending
            pending = ""
        if joinable and tokens(block) <= 320:
            if not pending:
                first = start
            pending = (pending + "\n\n" + block).strip()
            last, last_heading = end, heading
            continue
        label = location(heading, start, end)
        if tokens(block) <= 320:
            yield label, block
            continue
        # Prefer rows, code lines, or sentence endings. Only oversized units use overlap.
        units = block.splitlines() if kind in ("table","code","list") else re.split(r"(?<=[.!?।])\s+", block)
        separator = "\n" if kind in ("table","code","list") else " "
        buffer = ""
        for unit in units:
            combined = separator.join((buffer,unit)) if buffer else unit
            if tokens(combined) <= 320:
                buffer = combined
                continue
            if buffer.strip():
                yield label, buffer
            if tokens(unit) > 320:
                yield from ((label,piece) for piece in chunks(unit, size=320, overlap=32))
                buffer = ""
            else:
                buffer = unit
        if buffer.strip():
            yield label, buffer
    if pending:
        yield location(last_heading, first, last), pending
