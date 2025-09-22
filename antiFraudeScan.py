from __future__ import annotations
import json
import os
from dataclasses import dataclass, asdict
from typing import List, Tuple, Dict, Any
from datetime import datetime
import html

# --- Dependências principais ---
import fitz  # PyMuPDF
import numpy as np
from PIL import Image, ImageDraw, ImageChops
import pytesseract
import cv2

# --- Local fixo do Tesseract no Windows ---
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# --- Leitura de códigos de barras (opcional) ---
BARCODE_ENABLED = True
try:
    from pyzbar.pyzbar import decode as zbar_decode
except Exception:
    BARCODE_ENABLED = False

# ---------------------------- Config ---------------------------- #
OCR_LANG = "por+eng"
DPI = 300
FONT_SWITCH_THRESHOLD = 6        # muitos tipos/tamanhos de fonte na página -> suspeito
ELA_JPEG_QUALITY = 95
ELA_THRESHOLD = 25               # sensibilidade da ELA (quanto maior, mais agressivo)
MIN_SUSPECT_AREA = 200           # área mínima para desenhar caixa (px)

CRITICAL_KEYWORDS = [
    "endereço", "endere\u00E7o", "titular", "cpf", "cnpj",
    "instala\u00E7\u00E3o", "unidade consumidora", "n\u00FAmero do cliente",
    "c\u00F3digo de barras", "refer\u00EAncia", "m\u00EAs", "compet\u00EAncia",
]

@dataclass
class FontSpan:
    text: str
    font: str
    size: float
    bbox: Tuple[float, float, float, float]

@dataclass
class PageReport:
    page_index: int
    n_text_spans: int
    font_families: List[str]
    font_sizes: List[float]
    has_many_font_switches: bool
    counts: Dict[str, int]
    barcode_payloads: List[str]
    ocr_text_snippet: str
    critical_snippets: Dict[str, str]
    ela_regions: List[Tuple[int, int, int, int]]
    annotations: List[Dict[str, Any]]
    annotated_image_path: str
    suspicion_score: int            # novo: score simples de suspeita
    suspicion_level: str            # "Baixo", "Moderado", "Alto"

@dataclass
class DocumentReport:
    file: str
    pages: List[PageReport]

# ---------------------------- Utilidades ---------------------------- #

def render_page_pix(page: fitz.Page, dpi: int = DPI) -> Image.Image:
    mat = fitz.Matrix(dpi / 72.0, dpi / 72.0)
    pix = page.get_pixmap(matrix=mat, alpha=False)
    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    return img

def extract_font_spans(page: fitz.Page) -> List[FontSpan]:
    spans: List[FontSpan] = []
    data = page.get_text("dict")
    for block in data.get("blocks", []):
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                text = span.get("text", "").strip()
                if not text:
                    continue
                font = span.get("font", "")
                size = float(span.get("size", 0))
                bbox = tuple(span.get("bbox", [0, 0, 0, 0]))
                spans.append(FontSpan(text=text, font=font, size=size, bbox=bbox))
    return spans

def vector_raster_counts(page: fitz.Page) -> Dict[str, int]:
    return {
        "text": len(page.get_text("blocks")),
        "drawings": len(page.get_drawings()),
        "images": len(page.get_images(full=True)),
    }

def run_ocr(img: Image.Image, lang: str = OCR_LANG) -> str:
    gray = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2GRAY)
    gray = cv2.bilateralFilter(gray, 9, 75, 75)
    _, thr = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ocr_img = Image.fromarray(thr)
    text = pytesseract.image_to_string(ocr_img, lang=lang)
    return text

def find_critical_snippets(ocr_text: str) -> Dict[str, str]:
    result = {}
    low = ocr_text.lower()
    for key in CRITICAL_KEYWORDS:
        idx = low.find(key)
        if idx != -1:
            start = max(0, idx - 30)
            end = min(len(ocr_text), idx + 80)
            result[key] = ocr_text[start:end].replace("\n", " ")
    return result

def read_barcodes(img: Image.Image) -> List[str]:
    if not BARCODE_ENABLED:
        return []
    payloads = []
    for obj in zbar_decode(img):
        try:
            payloads.append(obj.data.decode("utf-8", errors="ignore"))
        except Exception:
            pass
    return payloads

def perform_ela(img: Image.Image, quality: int = ELA_JPEG_QUALITY) -> Image.Image:
    from io import BytesIO
    bio = BytesIO()
    img.convert("RGB").save(bio, "JPEG", quality=quality)
    bio.seek(0)
    comp = Image.open(bio).convert("RGB")
    ela = ImageChops.difference(img.convert("RGB"), comp)

    arr = np.array(ela).astype(np.float32)
    maxv = max(1.0, arr.max())
    factor = 255.0 / maxv
    arr = np.clip(arr * factor, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)

def ela_regions(img: Image.Image, threshold: int = ELA_THRESHOLD) -> List[Tuple[int, int, int, int]]:
    ela = np.array(perform_ela(img))
    gray = cv2.cvtColor(ela, cv2.COLOR_RGB2GRAY)
    _, thr = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    dil = cv2.dilate(thr, kernel, iterations=2)
    cnts, _ = cv2.findContours(dil, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for c in cnts:
        x, y, w, h = cv2.boundingRect(c)
        if w * h >= MIN_SUSPECT_AREA:
            boxes.append((x, y, x + w, y + h))
    return boxes

def annotate(img: Image.Image, spans: List[FontSpan], boxes: List[Tuple[int, int, int, int]],
             flags: Dict[str, Any]) -> Tuple[Image.Image, List[Dict[str, Any]]]:
    draw = ImageDraw.Draw(img)
    notes = []

    for (x1, y1, x2, y2) in boxes:
        draw.rectangle([x1, y1, x2, y2], outline=(255, 0, 0), width=3)
        notes.append({"type": "ela", "bbox": [int(x1), int(y1), int(x2), int(y2)],
                      "note": "Região com alto erro de recompressão (possível edição)"})

    if spans:
        sizes = np.array([s.size for s in spans])
        if len(sizes) >= 5:
            q1, q3 = np.percentile(sizes, [15, 85])
            for s in spans:
                if s.size < q1 or s.size > q3:
                    x1, y1, x2, y2 = map(int, s.bbox)
                    draw.rectangle([x1, y1, x2, y2], outline=(0, 255, 0), width=2)
                    notes.append({"type": "font_outlier", "bbox": [x1, y1, x2, y2],
                                  "font": s.font, "size": s.size})

    y = 10
    for key, val in flags.items():
        draw.text((10, y), f"{key}: {val}", fill=(0, 0, 0))
        y += 18

    return img, notes

def compute_suspicion(counts: Dict[str, int], has_many_fonts: bool, ela_boxes: int, barcode_count: int) -> Tuple[int, str]:
    score = 0
    if has_many_fonts:
        score += 2
    if ela_boxes >= 1:
        score += 2
    if counts.get("images", 0) > counts.get("text", 0):
        score += 1
    if barcode_count > 0 and counts.get("images", 0) >= 1 and counts.get("text", 0) <= 1:
        score += 1  # documento predominantemente raster mas com código -> pode ser colagem

    if score >= 4:
        level = "Alto"
    elif score >= 2:
        level = "Moderado"
    else:
        level = "Baixo"
    return score, level

# ---------------------------- Render HTML ---------------------------- #

def render_html_report(report: DocumentReport, out_dir: str) -> str:
    """Gera um arquivo report.html legível para usuário na pasta out_dir"""
    title = "Relatório antiFraudeScan"
    ts = datetime.now().strftime("%d/%m/%Y %H:%M:%S")

    # CSS simples + <details> para colapsar
    css = """
    body { font-family: Arial, sans-serif; margin: 24px; color: #222; }
    h1 { margin-bottom: 0; }
    .sub { color:#555; margin-top:4px; }
    .card { border:1px solid #e5e7eb; border-radius:12px; padding:16px; margin:16px 0; box-shadow: 0 2px 6px rgba(0,0,0,.04);}
    .badge { display:inline-block; padding:4px 10px; border-radius:999px; font-size:12px; margin-right:8px; }
    .b-low { background:#e0f2fe; color:#075985; }
    .b-mid { background:#fef3c7; color:#92400e; }
    .b-high{ background:#fee2e2; color:#991b1b; }
    .kv { display:grid; grid-template-columns: 180px 1fr; gap:6px 16px; margin-top:8px; }
    .kv div:nth-child(odd){ color:#555; }
    .mono { font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace; }
    details { margin-top:10px; }
    summary { cursor:pointer; font-weight:bold; }
    a.img { display:inline-block; margin-top:10px; }
    .pill { background:#f1f5f9; color:#0f172a; border-radius:8px; padding:2px 8px; font-size:12px; margin-right:6px; }
    """

    def badge(level: str) -> str:
        cls = {"Baixo": "b-low", "Moderado": "b-mid", "Alto": "b-high"}.get(level, "b-low")
        return f'<span class="badge {cls}">Risco {html.escape(level)}</span>'

    page_cards = []
    for p in report.pages:
        fam = ", ".join(sorted(set(p.font_families))) if p.font_families else "—"
        sizes = ", ".join(map(str, p.font_sizes)) if p.font_sizes else "—"
        crit_list = "".join(f"<li><span class='pill'>{html.escape(k)}</span> {html.escape(v)}</li>"
                            for k, v in p.critical_snippets.items())
        barcodes = "".join(f"<li class='mono'>{html.escape(code)}</li>" for code in p.barcode_payloads) or "<li>—</li>"

        card = f"""
        <div class="card">
          <h3>Página {p.page_index + 1} {badge(p.suspicion_level)}</h3>
          <div class="kv">
            <div>Spans de texto:</div><div>{p.n_text_spans}</div>
            <div>Famílias de fonte:</div><div>{html.escape(fam)}</div>
            <div>Tamanhos de fonte:</div><div>{html.escape(sizes)}</div>
            <div>Muitas trocas de fonte?</div><div>{'Sim' if p.has_many_font_switches else 'Não'}</div>
            <div>Elementos (texto/desenhos/imagens):</div>
            <div>text={p.counts.get('text',0)} • drawings={p.counts.get('drawings',0)} • images={p.counts.get('images',0)}</div>
            <div>Regiões ELA detectadas:</div><div>{len(p.ela_regions)}</div>
            <div>Códigos de barras lidos:</div><div>{len(p.barcode_payloads)}</div>
            <div>Score de suspeita:</div><div>{p.suspicion_score} ({html.escape(p.suspicion_level)})</div>
          </div>

          <details>
            <summary>Trechos OCR próximos a palavras-chave</summary>
            <ul>{crit_list or '<li>—</li>'}</ul>
          </details>

          <details>
            <summary>Códigos de barras (payloads)</summary>
            <ul>{barcodes}</ul>
          </details>

          <details>
            <summary>Caixas ELA (coordenadas)</summary>
            <pre class="mono">{html.escape(json.dumps(p.ela_regions, ensure_ascii=False, indent=2))}</pre>
          </details>

          <a class="img" href="{html.escape(os.path.relpath(p.annotated_image_path, out_dir))}" target="_blank">🖼️ Abrir imagem anotada da página</a>
        </div>
        """
        page_cards.append(card)

    html_doc = f"""<!doctype html>
<html lang="pt-br">
<head>
<meta charset="utf-8"/>
<title>{html.escape(title)}</title>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<style>{css}</style>
</head>
<body>
  <h1>{html.escape(title)}</h1>
  <div class="sub">Arquivo: <span class="mono">{html.escape(report.file)}</span></div>
  <div class="sub">Gerado em: {html.escape(ts)}</div>
  <div class="sub">Observação: este relatório é uma <b>triagem</b> de indícios — não substitui perícia.</div>
  {"".join(page_cards)}
</body>
</html>"""

    out_path = os.path.join(out_dir, "report.html")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html_doc)
    return out_path

# ---------------------------- Pipeline ---------------------------- #

def analyze_pdf(pdf_path: str, out_dir: str = "saida_fraude") -> DocumentReport:
    os.makedirs(out_dir, exist_ok=True)
    doc = fitz.open(pdf_path)
    pages: List[PageReport] = []

    for i, page in enumerate(doc):
        spans = extract_font_spans(page)
        counts = vector_raster_counts(page)
        families = sorted(list({s.font for s in spans}))
        sizes = sorted(list({round(s.size, 1) for s in spans}))
        has_many = (len(families) + len(sizes)) > FONT_SWITCH_THRESHOLD

        img = render_page_pix(page, DPI)
        ocr_text = run_ocr(img)
        crit = find_critical_snippets(ocr_text)
        barcodes = read_barcodes(img)
        boxes = ela_regions(img)

        flags = {
            "font_switches_gt_threshold": has_many,
            "images_vs_text": f"img={counts['images']} textBlocks={counts['text']} drawings={counts['drawings']}",
            "barcode_count": len(barcodes),
        }
        ann_img, ann_notes = annotate(img.copy(), spans, boxes, flags)
        out_img_path = os.path.join(out_dir, f"page_{i+1:02d}_annotated.png")
        ann_img.save(out_img_path)

        score, level = compute_suspicion(counts, has_many, len(boxes), len(barcodes))

        rep = PageReport(
            page_index=i,
            n_text_spans=len(spans),
            font_families=families,
            font_sizes=sizes,
            has_many_font_switches=has_many,
            counts=counts,
            barcode_payloads=barcodes,
            ocr_text_snippet=(ocr_text[:400] + ("..." if len(ocr_text) > 400 else "")),
            critical_snippets=crit,
            ela_regions=[(int(a), int(b), int(c), int(d)) for (a, b, c, d) in boxes],
            annotations=ann_notes,
            annotated_image_path=out_img_path,
            suspicion_score=score,
            suspicion_level=level,
        )
        pages.append(rep)

    report = DocumentReport(file=os.path.abspath(pdf_path), pages=pages)
    report_path = os.path.join(out_dir, "relatorio.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump({"file": report.file, "pages": [asdict(p) for p in pages]}, f, ensure_ascii=False, indent=2)

    html_path = render_html_report(report, out_dir)

    print(f"[OK] Relatório JSON salvo em: {os.path.abspath(report_path)}")
    print(f"[OK] Relatório HTML salvo em: {os.path.abspath(html_path)}")
    print(f"[OK] Imagens anotadas em: {os.path.abspath(out_dir)}")
    return report

# ---------------------------- CLI ---------------------------- #
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="antiFraudeScan – Triagem de indícios em comprovantes PDF")
    parser.add_argument("arquivo", help="Caminho do PDF a verificar")
    parser.add_argument("--saida", default="saida_fraude", help="Pasta de saída para imagens/relatório")
    parser.add_argument("--lang", default=OCR_LANG, help="Idiomas do Tesseract (ex: 'por+eng')")
    parser.add_argument("--dpi", type=int, default=DPI, help="DPI para rasterização")
    args = parser.parse_args()

    OCR_LANG = args.lang
    DPI = args.dpi

    analyze_pdf(args.arquivo, args.saida)
