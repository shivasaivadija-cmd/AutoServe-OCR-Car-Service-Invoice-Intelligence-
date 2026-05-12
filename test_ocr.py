"""
test_ocr.py — AutoServe OCR local test
Generates a realistic car service invoice PNG and runs OCR extraction on it.
Run: python test_ocr.py
"""

import sys, os, json, time, textwrap
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'backend'))

import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

# ─── Generate Sample Invoice Image ───────────────────────────────────────────

def draw_text(draw, text, pos, size=14, color=(30,30,30), bold=False):
    try:
        font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold \
               else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
        font = ImageFont.truetype(font_path, size)
    except:
        font = ImageFont.load_default()
    draw.text(pos, text, fill=color, font=font)

def create_sample_invoice(path="sample_invoice.png"):
    W, H = 900, 1280
    img = Image.new("RGB", (W, H), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)

    # Header bar
    draw.rectangle([0, 0, W, 100], fill=(20, 30, 60))
    draw_text(draw, "SPEEDY AUTO SERVICE CENTER", (50, 18), 26, (255,200,50), bold=True)
    draw_text(draw, "GST No: 27AABCS1234Z1ZB  |  Ph: +91 98765 43210", (50, 56), 13, (180,200,255))
    draw_text(draw, "123 NH-7, Jabalpur Road, Mandla - 481661 (MP)", (50, 76), 12, (150,180,240))

    # Invoice title
    draw.rectangle([0, 100, W, 135], fill=(240, 245, 255))
    draw_text(draw, "TAX INVOICE / SERVICE BILL", (50, 109), 18, (20,30,60), bold=True)
    draw_text(draw, "Invoice No: SAS/2024/1189", (580, 109), 14, (80,80,80))

    y = 155

    # Customer + Vehicle info block
    draw.rectangle([30, y, 440, y+170], outline=(200,200,200), width=1)
    draw.rectangle([460, y, W-30, y+170], outline=(200,200,200), width=1)

    draw_text(draw, "CUSTOMER DETAILS", (40, y+8), 11, (100,100,120))
    draw_text(draw, "Customer Name  : Mr. Ramesh Kumar Patel", (40, y+30), 13, (30,30,30), bold=False)
    draw_text(draw, "Mobile Number  : +91 99887 76655", (40, y+52), 13, (30,30,30))
    draw_text(draw, "Address        : Mohgaon Road, Mandla", (40, y+74), 13, (30,30,30))
    draw_text(draw, "Service Date   : 08/05/2024", (40, y+96), 13, (30,30,30))
    draw_text(draw, "Next Service   : 08/11/2024", (40, y+118), 13, (30,30,30))
    draw_text(draw, "Payment Mode   : Cash", (40, y+140), 13, (30,30,30))

    draw_text(draw, "VEHICLE DETAILS", (470, y+8), 11, (100,100,120))
    draw_text(draw, "Reg. Number  : MP 40 CX 7712", (470, y+30), 13, (30,30,30))
    draw_text(draw, "Vehicle Model: Maruti Swift VXI", (470, y+52), 13, (30,30,30))
    draw_text(draw, "KM Reading   : 45,820 KM", (470, y+74), 13, (30,30,30))
    draw_text(draw, "Job Card No  : JC/2024/0892", (470, y+96), 13, (30,30,30))
    draw_text(draw, "Technician   : Suresh Mehra", (470, y+118), 13, (30,30,30))
    draw_text(draw, "Fuel Level   : 1/2", (470, y+140), 13, (30,30,30))

    y += 190

    # Table header
    draw.rectangle([30, y, W-30, y+32], fill=(20,30,60))
    cols = [30, 80, 370, 500, 600, 700, 800, W-30]
    headers = ["Sr.", "Description / Service Performed", "Qty", "Rate", "Disc%", "Tax", "Amount"]
    for i, h in enumerate(headers):
        draw_text(draw, h, (cols[i]+6, y+9), 12, (255,255,255), bold=True)

    # Table rows
    items = [
        ("1", "Engine Oil Change - Castrol GTX 10W40 (4L)", "4", "380.00", "0", "18%", "1,520.00"),
        ("2", "Oil Filter Replacement - Genuine", "1", "280.00", "0", "18%", "280.00"),
        ("3", "Air Filter Cleaning & Check", "1", "150.00", "0", "18%", "150.00"),
        ("4", "Coolant Top-up & Radiator Check", "1", "200.00", "0", "18%", "200.00"),
        ("5", "Brake Pad Inspection (Front & Rear)", "1", "0.00", "0", "0%", "0.00"),
        ("6", "Wheel Alignment & Balancing", "4", "450.00", "0", "18%", "450.00"),
        ("7", "AC Filter Cleaning", "1", "250.00", "0", "18%", "250.00"),
        ("8", "Spark Plug Replacement x4 - NGK", "4", "320.00", "0", "28%", "1,280.00"),
        ("9", "Labour Charges - General Service", "1", "600.00", "0", "18%", "600.00"),
        ("10","Consumables & Sundries", "1", "180.00", "0", "18%", "180.00"),
    ]

    row_colors = [(255,255,255), (248,250,255)]
    y += 32
    for idx, row in enumerate(items):
        bg = row_colors[idx % 2]
        draw.rectangle([30, y, W-30, y+28], fill=bg, outline=(220,220,220))
        for i, val in enumerate(row):
            draw_text(draw, val, (cols[i]+6, y+7), 12, (30,30,30))
        y += 28

    # Totals section
    y += 16
    draw.line([30, y, W-30, y], fill=(200,200,200), width=1)
    y += 12

    totals = [
        ("Subtotal :", "4,910.00", False),
        ("CGST (9%) :", "295.55", False),
        ("SGST (9%) :", "295.55", False),
        ("Discount :", "- 100.00", False),
        ("Round Off :", "- 0.10", False),
    ]
    for label, val, bold in totals:
        draw_text(draw, label, (580, y), 13, (60,60,60))
        draw_text(draw, "Rs. " + val, (710, y), 13, (30,30,30))
        y += 22

    # Grand Total
    y += 6
    draw.rectangle([540, y, W-30, y+40], fill=(20,30,60))
    draw_text(draw, "GRAND TOTAL :", (550, y+10), 15, (255,200,50), bold=True)
    draw_text(draw, "Rs. 5,401.00", (700, y+10), 16, (255,255,255), bold=True)
    y += 55

    # Amount in words
    draw_text(draw, "Amount in Words: Five Thousand Four Hundred One Rupees Only", (30, y), 12, (60,60,80))
    y += 30

    # Footer
    draw.line([30, H-110, W-30, H-110], fill=(200,200,200), width=1)
    draw_text(draw, "Terms & Conditions:", (30, H-100), 11, (100,100,100), bold=True)
    draw_text(draw, "• Warranty on labour: 1 month / 1000 KM  • Parts warranty as per manufacturer", (30, H-82), 11, (100,100,100))
    draw_text(draw, "• Customer signature confirms receipt of vehicle in satisfactory condition", (30, H-64), 11, (100,100,100))
    draw_text(draw, "Customer Signature: _______________", (30, H-38), 12, (60,60,60))
    draw_text(draw, "Authorized Signatory: _______________", (550, H-38), 12, (60,60,60))

    img.save(path, dpi=(300, 300))
    print(f"✅ Sample invoice saved: {path}")
    return path

# ─── Run OCR Test ─────────────────────────────────────────────────────────────

def test_extraction():
    from main import preprocess_image, run_tesseract_ocr, parse_invoice, PADDLE_AVAILABLE, run_paddle_ocr

    # Generate invoice
    invoice_path = "sample_invoice.png"
    create_sample_invoice(invoice_path)

    # Load & preprocess
    img = cv2.imread(invoice_path)
    processed = preprocess_image(img)

    # OCR
    t0 = time.time()
    if PADDLE_AVAILABLE:
        print("🤖 Running PaddleOCR...")
        text, conf = run_paddle_ocr(img)
        engine = "PaddleOCR"
    else:
        print("🤖 Running Tesseract OCR...")
        text, conf = run_tesseract_ocr(processed)
        engine = "Tesseract"

    elapsed = round(time.time() - t0, 2)
    print(f"⏱  OCR completed in {elapsed}s | Confidence: {conf:.1%} | Engine: {engine}")

    # Parse
    result = parse_invoice(text)
    result["confidence"] = round(conf, 3)
    result["engine_used"] = engine
    result["processing_time"] = elapsed

    # Print results
    print("\n" + "═"*60)
    print("  EXTRACTED INVOICE DATA")
    print("═"*60)
    fields = [
        ("Service Center",    result.get("service_center_name")),
        ("Customer Name",     result.get("customer_name")),
        ("Vehicle Number",    result.get("vehicle_number")),
        ("Vehicle Model",     result.get("vehicle_model")),
        ("Service Date",      result.get("service_date")),
        ("Next Service Date", result.get("next_service_date")),
        ("KM on Service Day", result.get("km_on_service")),
        ("Invoice Number",    result.get("invoice_number")),
        ("Contact Number",    result.get("contact_number")),
        ("Technician",        result.get("technician_name")),
        ("Payment Mode",      result.get("payment_mode")),
        ("Subtotal",          result.get("subtotal")),
        ("Tax Amount",        result.get("tax_amount")),
        ("Discount",          result.get("discount_amount")),
        ("Grand Total",       result.get("grand_total")),
    ]
    for k, v in fields:
        icon = "✅" if v else "⚠️ "
        print(f"  {icon}  {k:<22}: {v or 'Not detected'}")

    items = result.get("service_items", [])
    print(f"\n  📋  Service Items Detected: {len(items)}")
    for it in items:
        print(f"       [{it['sr_no']}] {it['description'][:50]:<50}  ₹ {it['amount']}")

    # Save JSON
    with open("extracted_invoice.json", "w") as f:
        json.dump(result, f, indent=2)
    print("\n✅ Full result saved to: extracted_invoice.json")
    print("═"*60 + "\n")

if __name__ == "__main__":
    test_extraction()
