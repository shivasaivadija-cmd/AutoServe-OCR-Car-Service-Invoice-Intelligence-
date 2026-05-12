import os, re, sys, json, io, time, logging, base64, warnings
from pathlib import Path
from typing import Optional, List, Dict, Any
from datetime import datetime

import numpy as np
import cv2
import fitz  # PyMuPDF
from PIL import Image, ImageEnhance, ImageFilter
import pytesseract

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ─── Try PaddleOCR ───────────────────────────────────────────────────────────P
PADDLE_AVAILABLE = False
paddle_ocr = None
try:
    from paddleocr import PaddleOCR
    import inspect
    _sig = inspect.signature(PaddleOCR.__init__).parameters
    _kwargs = dict(use_angle_cls=True, lang="en")
    if "show_log" in _sig: _kwargs["show_log"] = False
    if "verbose" in _sig: _kwargs["verbose"] = False
    paddle_ocr = PaddleOCR(**_kwargs)
    PADDLE_AVAILABLE = True
    logger.info("✅ PaddleOCR loaded successfully")
except Exception as e:
    logger.warning(f"⚠️  PaddleOCR unavailable, using Tesseract: {e}")

# ─── FastAPI App ──────────────────────────────────────────────────────────────
app = FastAPI(title="Car Service Invoice OCR", version="2.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_credentials=True,
    allow_methods=["*"], allow_headers=["*"],
)

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

FRONTEND_DIR = Path(__file__).parent.parent / "frontend"

# ─── Models ──────────────────────────────────────────────────────────────────
class ServiceItem(BaseModel):
    sr_no: str = ""
    description: str = ""
    quantity: str = ""
    rate: str = ""
    amount: str = ""
    tax: str = ""
    discount: str = ""

class InvoiceData(BaseModel):
    customer_name: str = ""
    vehicle_number: str = ""
    vehicle_model: str = ""
    service_date: str = ""
    next_service_date: str = ""
    km_on_service: str = ""
    service_center_name: str = ""
    invoice_number: str = ""
    contact_number: str = ""
    address: str = ""
    service_items: List[ServiceItem] = []
    subtotal: str = ""
    tax_amount: str = ""
    discount_amount: str = ""
    # Keep existing field for compatibility, but UI will show Amount Paid
    grand_total: str = ""
    amount_paid: str = ""
    payment_mode: str = ""
    technician_name: str = ""
    raw_text: str = ""
    confidence: float = 0.0
    engine_used: str = ""
    processing_time: float = 0.0


# ─── Image Preprocessing ──────────────────────────────────────────────────────
def preprocess_image(img_array: np.ndarray) -> np.ndarray:
    """Multi-step preprocessing for maximum OCR accuracy."""
    # Convert to grayscale
    if len(img_array.shape) == 3:
        gray = cv2.cvtColor(img_array, cv2.COLOR_BGR2GRAY)
    else:
        gray = img_array.copy()

    # Upscale small images
    h, w = gray.shape[:2]
    if max(h, w) < 1500:
        scale = 2.0
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    # Deskew
    gray = deskew(gray)

    # Denoise
    gray = cv2.fastNlMeansDenoising(gray, h=10)

    # CLAHE for contrast
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)

    # Sharpening kernel
    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    gray = cv2.filter2D(gray, -1, kernel)

    # Adaptive threshold
    binary = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 31, 10
    )
    return binary

def deskew(image: np.ndarray) -> np.ndarray:
    """Deskew document image."""
    try:
        coords = np.column_stack(np.where(image < 127))
        if len(coords) < 10:
            return image
        angle = cv2.minAreaRect(coords)[-1]
        if angle < -45:
            angle = -(90 + angle)
        else:
            angle = -angle
        if abs(angle) < 0.5 or abs(angle) > 10:
            return image
        (h, w) = image.shape[:2]
        M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
        return cv2.warpAffine(image, M, (w, h),
                              flags=cv2.INTER_CUBIC,
                              borderMode=cv2.BORDER_REPLICATE)
    except:
        return image

# ─── OCR Engines ─────────────────────────────────────────────────────────────
def run_paddle_ocr(image: np.ndarray) -> tuple[str, float]:
    """Run PaddleOCR and return (text, confidence)."""
    try:
        if image is None:
            raise ValueError("Empty image")
        if image.dtype != np.uint8:
            image = image.astype(np.uint8)

        # Convert OpenCV BGR -> RGB (helps PaddleOCR)
        if len(image.shape) == 3 and image.shape[2] == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        results = paddle_ocr.ocr(image)

        # DEBUG: log PaddleOCR results structure safely
        try:
            logger.info(
                "PaddleOCR results type=%s len=%s first0=%s",
                type(results).__name__,
                (len(results) if isinstance(results, list) else None),
                (bool(results and isinstance(results, list) and len(results) > 0 and results[0])),
            )
        except Exception:
            pass

        lines, confidences = [], []
        if results and results[0]:

            # Sort by Y position (top to bottom)
            boxes = sorted(results[0], key=lambda x: (x[0][0][1] + x[0][2][1]) / 2)
            for box in boxes:
                text = box[1][0]
                conf = box[1][1]
                if text.strip():
                    lines.append(text.strip())
                    confidences.append(conf)

        avg_conf = float(np.mean(confidences)) if confidences else 0.0
        return "\n".join(lines), avg_conf
    except Exception:
        # Fail soft so caller can fall back to Tesseract
        return "", 0.0

def run_tesseract_ocr(image: np.ndarray) -> tuple[str, float]:
    """Run Tesseract OCR with optimal config."""
    pil_img = Image.fromarray(image)
    configs = [
        "--oem 3 --psm 6 -c preserve_interword_spaces=1",
        "--oem 3 --psm 4",
        "--oem 1 --psm 3",
    ]
    best_text, best_conf = "", 0.0
    for cfg in configs:
        try:
            data = pytesseract.image_to_data(pil_img, config=cfg,
                                              output_type=pytesseract.Output.DICT)
            words = [w for w, c in zip(data["text"], data["conf"])
                     if w.strip() and int(c) > 0]
            confs = [int(c) for w, c in zip(data["text"], data["conf"])
                     if w.strip() and int(c) > 0]
            text = pytesseract.image_to_string(pil_img, config=cfg)
            conf = float(np.mean(confs)) / 100 if confs else 0.0
            if conf > best_conf:
                best_text, best_conf = text, conf
        except:
            continue
    return best_text, best_conf

# ─── PDF Handling ─────────────────────────────────────────────────────────────
def pdf_to_images(pdf_bytes: bytes) -> List[np.ndarray]:
    """Convert PDF pages to high-res images."""
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    images = []
    for page in doc:
        mat = fitz.Matrix(3.0, 3.0)  # 3x zoom = ~216 DPI
        pix = page.get_pixmap(matrix=mat, colorspace=fitz.csRGB)
        img = np.frombuffer(pix.samples, dtype=np.uint8)
        img = img.reshape(pix.height, pix.width, 3)
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        images.append(img)
    return images

# ─── Invoice Field Parser ─────────────────────────────────────────────────────
def clean_value(v: str) -> str:
    return re.sub(r'\s+', ' ', v).strip()

# Label stop words — prevent values from bleeding into next field labels
_STOP = re.compile(
    r'\b(vehicle|customer|mobile|phone|reg|model|km|address|date|service|invoice|'
    r'bill|job|payment|technician|mechanic|next|current|odometer|contact|'
    r'email|gst|pan|tax|total|amount|sub|discount|sgst|cgst|igst|branch)\b',
    re.I
)

def find_after_label(text: str, patterns: List[str], lines: List[str] = None) -> str:
    """Find value after a label in text using multiple pattern strategies."""
    for pat in patterns:
        m = re.search(pat + r'[:\-\s]*([^\n]{1,100})', text, re.IGNORECASE)
        if m:
            raw = m.group(1)
            # Truncate at next label keyword
            stop = _STOP.search(raw)
            if stop and stop.start() > 2:
                raw = raw[:stop.start()]
            val = clean_value(raw)
            # Remove leading punctuation artifacts
            val = re.sub(r'^[:\-\.\|\s]+', '', val).strip()
            if val and 2 <= len(val) < 120:
                return val
    return ""

def extract_date(text: str) -> str:
    """Extract date in various formats."""
    patterns = [
        r'\b(\d{1,2}[\/\-\.]\d{1,2}[\/\-\.]\d{2,4})\b',
        r'\b(\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{2,4})\b',
        r'\b((?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2},?\s+\d{4})\b',
    ]
    for pat in patterns:
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            return m.group(1)
    return ""

def extract_amount(text: str) -> str:
    """Extract currency amount."""
    patterns = [
        r'(?:Rs\.?|INR|₹)\s*([0-9,]+(?:\.\d{1,2})?)',
        r'([0-9]{1,3}(?:,\d{3})*(?:\.\d{1,2})?)',
    ]
    for pat in patterns:
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            return m.group(1)
    return ""

def parse_service_table(text: str) -> List[ServiceItem]:
    """Parse service line items from invoice text."""
    items = []
    lines = text.split('\n')

    # Look for table-like patterns
    table_patterns = [
        r'(\d+)\s+(.+?)\s+(\d+(?:\.\d+)?)\s+(\d+(?:,\d+)*(?:\.\d+)?)\s+(\d+(?:,\d+)*(?:\.\d+)?)',
        r'(\d+)\.\s*(.{5,60}?)\s+(?:(\d+)\s+)?(?:(?:Rs\.?|₹)?\s*(\d+(?:,\d+)*(?:\.\d+)?))',
    ]

    in_table = False
    sr = 1
    for i, line in enumerate(lines):
        line = line.strip()
        if not line:
            continue

        # Detect table header
        if re.search(r'(description|particulars|service|item|works)', line, re.I):
            in_table = True
            continue

        if in_table:
            for pat in table_patterns:
                m = re.match(pat, line, re.IGNORECASE)
                if m:
                    groups = m.groups()
                    item = ServiceItem(
                        sr_no=groups[0] if groups[0] else str(sr),
                        description=clean_value(groups[1]) if len(groups) > 1 else line,
                        quantity=groups[2] if len(groups) > 2 and groups[2] else "1",
                        rate=groups[3] if len(groups) > 3 and groups[3] else "",
                        amount=groups[4] if len(groups) > 4 and groups[4] else groups[-1] if groups else "",
                    )
                    if item.description:
                        items.append(item)
                        sr += 1
                    break
            else:
                # Try simpler: line with amount at end
                m2 = re.match(r'(.{5,60}?)\s+(\d{1,3}(?:,\d{3})*(?:\.\d{2})?)\s*$', line)
                if m2 and not re.search(r'(total|tax|grand|subtotal|gst|cgst|sgst|discount)', line, re.I):
                    items.append(ServiceItem(
                        sr_no=str(sr),
                        description=clean_value(m2.group(1)),
                        amount=m2.group(2),
                    ))
                    sr += 1

    # If no table found, look for service keywords
    if not items:
        service_keywords = r'(oil\s+change|filter|brake|tyre|tire|wheel|engine|battery|ac|coolant|wash|alignment|inspection|labour|labor|parts?|service charge|repair)'
        for i, line in enumerate(lines):
            if re.search(service_keywords, line, re.I) and len(line) > 5:
                amounts = re.findall(r'(\d{1,3}(?:,\d{3})*(?:\.\d{2})?)', line)
                items.append(ServiceItem(
                    sr_no=str(len(items)+1),
                    description=clean_value(re.sub(r'\d{3,}.*', '', line).strip()),
                    amount=amounts[-1] if amounts else "",
                    rate=amounts[0] if len(amounts) > 1 else "",
                ))

    return items[:30]  # cap at 30 items

def parse_invoice(raw_text: str) -> dict:
    """Parse invoice fields from raw OCR text."""
    text = raw_text
    lines = [l.strip() for l in text.split('\n') if l.strip()]
    full = '\n'.join(lines)

    # ── Service Center Name ──────────────────────────────────────────
    service_center = ""
    # Usually the first 1-3 lines, often in caps
    for line in lines[:5]:
        if len(line) > 4 and re.search(r'(service|motor|auto|car|garage|workshop|works)', line, re.I):
            service_center = line
            break
    if not service_center and lines:
        # Take the first substantial line
        for line in lines[:3]:
            if len(line) > 5 and not re.search(r'(invoice|bill|tax)', line, re.I):
                service_center = line
                break

    # ── Customer Name ────────────────────────────────────────────────
    customer_name = find_after_label(full, [
        r"customer['s]?\s*name", r"bill\s*to", r"client\s*name",
        r"name\s*of\s*customer", r"owner", r"mr\.?|mrs\.?|ms\.?", r"customer"
    ])
    if not customer_name:
        # Look for "Mr./Mrs." pattern
        m = re.search(r'\b(Mr\.?|Mrs\.?|Ms\.?|Dr\.?)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,3})', full)
        if m:
            customer_name = m.group(0)

    # ── Invoice Number ───────────────────────────────────────────────
    invoice_no = find_after_label(full, [
        r"invoice\s*(?:no\.?|number|#)", r"bill\s*(?:no\.?|number|#)",
        r"receipt\s*(?:no\.?|number|#)", r"job\s*(?:card|no\.?)"
    ])
    if not invoice_no:
        m = re.search(r'\b(?:INV|BILL|JC|RC)[-/]?\d+\b', full, re.I)
        if m:
            invoice_no = m.group(0)

    # ── Service Date ────────────────────────────────────────────────
    service_date = find_after_label(full, [
        r"service\s*date", r"date\s*of\s*service", r"job\s*date",
        r"entry\s*date", r"in\s*date", r"date"
    ])
    if service_date:
        d = extract_date(service_date)
        if d:
            service_date = d
    else:
        service_date = extract_date(full)

    # ── Next Service Date ────────────────────────────────────────────
    next_service = find_after_label(full, [
        r"next\s*service\s*(?:date)?", r"due\s*(?:for\s*)?service",
        r"next\s*visit", r"next\s*due"
    ])
    if next_service:
        d = extract_date(next_service)
        if d:
            next_service = d

    # ── KM on Service Day ────────────────────────────────────────────
    km = find_after_label(full, [
        r"(?:current\s*)?(?:km|kms|kilometers?|odometer|mileage|milage|odo)",
        r"km\s*(?:reading|at\s*service)", r"reading"
    ])

    # Ensure km_on_service is only an integer (no extra OCR text like full name)
    if km:
        m = re.search(r"\b(\d{1,3}(?:,\d{3})+|\d{3,6})\b", km)
        km = m.group(1) if m else ""

    if not km:
        m = re.search(r'\b(\d{1,3}(?:,\d{3})+|\d{3,6})\s*(?:km|kms|kilometers?)\b', full, re.I)
        if m:
            km = m.group(1)

    # Normalize commas (optional display consistency)
    if km:
        km = km.replace(",", "")

    # ── Vehicle Number ───────────────────────────────────────────────
    vehicle_no = find_after_label(full, [
        r"reg(?:istration)?\s*(?:no\.?|number|#)?", r"vehicle\s*(?:no\.?|number|reg)",
        r"car\s*(?:no\.?|number|reg)", r"reg\.?\s*no"
    ])
    if not vehicle_no:
        m = re.search(r'\b([A-Z]{2}[-\s]?\d{2}[-\s]?[A-Z]{1,2}[-\s]?\d{4})\b', full)
        if m:
            vehicle_no = m.group(1)

    # ── Vehicle Model ────────────────────────────────────────────────
    vehicle_model = find_after_label(full, [
        r"vehicle\s*(?:model|make|type)", r"model\s*(?:name)?",
        r"make\s*(?:&\s*model)?", r"car\s*model"
    ])

    # ── Contact ──────────────────────────────────────────────────────
    contact = find_after_label(full, [
        r"(?:mobile|phone|contact|cell|tel)(?:\s*no\.? )?", r"mob"
    ])
    if not contact:
        m = re.search(r'\b(\+?91[-\s]?\d{10}|\d{10})\b', full)
        if m:
            contact = m.group(1)

    # ── Address ──────────────────────────────────────────────────────
    address = find_after_label(full, [r"address", r"location", r"branch"])

    # ── Grand Total ──────────────────────────────────────────────────
    grand_total = find_after_label(full, [
        r"grand\s*total", r"net\s*(?:amount|total)", r"total\s*amount",
        r"amount\s*payable", r"total\s*payable", r"total\s*due",
        r"payable\s*amount", r"bill\s*amount"
    ])
    if grand_total:
        a = extract_amount(grand_total)
        if a:
            grand_total = a

    # Amount Paid (autofill fallback to grand_total if not detected)
    amount_paid = find_after_label(full, [
        r"amount\s*paid", r"paid\s*amount", r"payment\s*received",
        r"cash\s*received", r"received", r"paid\s*by",
        r"total\s*paid", r"paid\s*total", r"amount\s*received",
        r"balance\s*due\s*to\s*be\s*paid", r"balance\s*due",
        r"paid"
    ])
    if amount_paid:
        a = extract_amount(amount_paid)
        if a:
            amount_paid = a

    if not grand_total:
        m2 = re.search(r'amount\s+in\s+words', full, re.I)
        if m2:
            nearby = full[max(0, m2.start()-400):m2.start()]
            lbl = re.findall(r'(?:Rs\.?|\u20b9)\s*([0-9,]+(?:\.\d{1,2})?)', nearby, re.I)
            if lbl:
                grand_total = lbl[-1]
    if not grand_total:
        lbl2 = re.findall(r'(?:Rs\.?|\u20b9|INR)\s*([0-9,]+(?:\.\d{1,2})?)', full, re.I)
        cands = []
        for a in lbl2:
            try:
                v = float(a.replace(',',''))
                if 100 <= v <= 999999:
                    cands.append((v, a))
            except:
                pass
        if cands:
            grand_total = max(cands, key=lambda x: x[0])[1]

    # ── Subtotal / Tax / Discount ─────────────────────────────────────
    subtotal = find_after_label(full, [r"sub\s*total", r"taxable\s*amount", r"basic\s*amount"])
    if subtotal:
        a = extract_amount(subtotal)
        if a:
            subtotal = a

    tax = find_after_label(full, [r"(?:total\s*)?(?:gst|cgst|sgst|igst|vat|tax)(?:\s*@\d+%)?", r"tax\s*amount"])
    if tax:
        a = extract_amount(tax)
        if a:
            tax = a

    discount = find_after_label(full, [r"discount", r"less\s*discount", r"rebate"])
    if discount:
        a = extract_amount(discount)
        if a:
            discount = a

    # ── Payment Mode ─────────────────────────────────────────────────
    payment_mode = find_after_label(full, [r"payment\s*(?:mode|method|type)", r"paid\s*by", r"paid\s*via"])

    # ── Technician ───────────────────────────────────────────────────
    tech = find_after_label(full, [
        r"technician", r"mechanic", r"service\s*(?:advisor|executive|by)",
        r"prepared\s*by", r"checked\s*by", r"serviced\s*by"
    ])

    # ── Service Items ────────────────────────────────────────────────
    service_items = parse_service_table(full)

    return {
        "customer_name": customer_name,
        "vehicle_number": vehicle_no,
        "vehicle_model": vehicle_model,
        "service_date": service_date,
        "next_service_date": next_service,
        "km_on_service": km,
        "service_center_name": service_center,
        "invoice_number": invoice_no,
        "contact_number": contact,
        "address": address,
        "service_items": [i.dict() for i in service_items],
        "subtotal": subtotal,
        "tax_amount": tax,
        "discount_amount": discount,
        "grand_total": grand_total,
        "amount_paid": amount_paid,
        "payment_mode": payment_mode,
        "technician_name": tech,
        "raw_text": raw_text,
    }


# ─── Main Extraction Endpoint ─────────────────────────────────────────────────
@app.post("/extract", response_model=InvoiceData)
async def extract_invoice(file: UploadFile = File(...)):
    t0 = time.time()
    content = await file.read()
    ext = Path(file.filename).suffix.lower()

    images: List[np.ndarray] = []

    if ext == ".pdf":
        images = pdf_to_images(content)
    elif ext in (".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"):
        arr = np.frombuffer(content, np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise HTTPException(400, "Could not decode image")
        images = [img]
    else:
        raise HTTPException(400, f"Unsupported file type: {ext}")

    all_text, all_conf = [], []
    engine_used = ""

    for img in images:
        processed = preprocess_image(img)

        paddle_text = ""
        paddle_conf = 0.0

        if PADDLE_AVAILABLE:
            try:
                # PaddleOCR needs BGR color image
                paddle_text, paddle_conf = run_paddle_ocr(img)
            except Exception as e:
                logger.warning(f"PaddleOCR failed: {e}")
                paddle_text, paddle_conf = "", 0.0

        # If Paddle produced useful text, use it.
        # Otherwise always fall back to Tesseract (this fixes cases where
        # Paddle returns empty text and previously caused full extraction failure).
        if paddle_text and paddle_text.strip() and paddle_conf >= 0.0:
            all_text.append(paddle_text)
            all_conf.append(float(paddle_conf))
            engine_used = "PaddleOCR"
            continue

        # Tesseract fallback (try original + preprocessed and pick best non-empty)
        text1, conf1 = run_tesseract_ocr(img)
        text2, conf2 = run_tesseract_ocr(processed)

        candidates = [
            (text1.strip(), conf1, text1),
            (text2.strip(), conf2, text2),
        ]
        candidates = [c for c in candidates if c[0]]
        if candidates:
            # prefer higher confidence, then longer text
            best = max(candidates, key=lambda x: (x[1], len(x[2])))
            text, conf = best[2], best[1]
        else:
            text, conf = text2, conf2

        all_text.append(text)
        all_conf.append(float(conf))
        engine_used = "Tesseract"


    raw_text = "\n\n--- PAGE BREAK ---\n\n".join(all_text)
    avg_conf = float(np.mean(all_conf)) if all_conf else 0.0

    parsed = parse_invoice(raw_text)
    parsed["confidence"] = round(avg_conf, 3)
    parsed["engine_used"] = engine_used
    parsed["processing_time"] = round(time.time() - t0, 2)

    return InvoiceData(**parsed)

@app.get("/health")
def health():
    return {
        "status": "running",
        "paddle_available": PADDLE_AVAILABLE,
        "tesseract": True,
        "version": "2.0"
    }

@app.get("/", response_class=HTMLResponse)
def root():
    html_path = FRONTEND_DIR / "index.html"
    if html_path.exists():
        return HTMLResponse(html_path.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>Service Invoice OCR API</h1><p>POST /extract with file</p>")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.main:app", host="0.0.0.0", port=8000, reload=True)

