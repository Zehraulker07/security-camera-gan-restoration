import base64
import io
import os
import time
import numpy as np
import torch
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageDraw, ImageFilter
from torchvision import transforms

from model_mimari import Generator

app = FastAPI(title="Güvenlik Kamerası Görüntü Restorasyonu")
app.mount("/static", StaticFiles(directory="static"), name="static")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

GAN_WEIGHTS = "models/en_iyi_generator_final.pth"
YOLO_WEIGHTS = "models/best.pt"

# 1. GAN Modelini Yükle (Dosya yoksa Test Moduna geç)
gan_loaded = False
generator = Generator().to(device)
if os.path.exists(GAN_WEIGHTS):
    generator.load_state_dict(torch.load(GAN_WEIGHTS, map_location=device))
    generator.eval()
    gan_loaded = True
    print(f"[BİLGİ] Gerçek GAN ağırlıkları yüklendi: {GAN_WEIGHTS} ({device})")
else:
    print("[TEST MODU] GAN ağırlık dosyası henüz yok, arayüz test modu aktif.")

# 2. YOLOv8m Modelini Yükle (Dosya yoksa Test Moduna geç)
yolo_loaded = False
yolo_model = None
if os.path.exists(YOLO_WEIGHTS):
    from ultralytics import YOLO
    yolo_model = YOLO(YOLO_WEIGHTS)
    yolo_loaded = True
    print(f"[BİLGİ] Gerçek YOLOv8m ağırlıkları yüklendi: {YOLO_WEIGHTS}")
else:
    print("[TEST MODU] YOLO ağırlık dosyası henüz yok, örnek tespit kutuları aktif.")

to_tensor = transforms.ToTensor()
to_pil = transforms.ToPILImage()


def pil_to_base64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{encoded}"


def run_yolo_or_mock(img: Image.Image, is_restored: bool):
    """Gerçek YOLO modeli varsa tespit yapar, yoksa arayüz testi için örnek kutu çizer."""
    if yolo_loaded and yolo_model is not None:
        results = yolo_model.predict(img, conf=0.25, verbose=False)[0]
        # BGR -> RGB çevrimi
        plotted_rgb = results.plot()[:, :, ::-1]
        annotated_img = Image.fromarray(plotted_rgb)

        detections = []
        for box in results.boxes:
            cls_id = int(box.cls[0].item())
            conf = round(float(box.conf[0].item()) * 100, 1)
            label = results.names.get(cls_id, str(cls_id))
            detections.append({"sinif": label, "guven": conf})
        return annotated_img, detections

    # Test Modu (Ağırlıklar gelene kadar arayüzü test etmek için)
    annotated = img.copy()
    draw = ImageDraw.Draw(annotated)
    w, h = annotated.size
    if not is_restored:
        # Bozuk görüntüde düşük güvenle tek tespit simülasyonu
        box = [int(w * 0.28), int(h * 0.25), int(w * 0.55), int(h * 0.62)]
        draw.rectangle(box, outline="#f59e0b", width=2)
        draw.text((box[0], max(0, box[1] - 14)), "yuz 34.2%", fill="#f59e0b")
        return annotated, [{"sinif": "yuz", "guven": 34.2}]
    else:
        # Onarılmış görüntüde yüksek güvenle yüz + plaka tespiti simülasyonu
        box1 = [int(w * 0.28), int(h * 0.25), int(w * 0.55), int(h * 0.62)]
        box2 = [int(w * 0.35), int(h * 0.68), int(w * 0.68), int(h * 0.84)]
        draw.rectangle(box1, outline="#10b981", width=3)
        draw.text((box1[0], max(0, box1[1] - 14)), "yuz 91.8%", fill="#10b981")
        draw.rectangle(box2, outline="#38bdf8", width=3)
        draw.text((box2[0], max(0, box2[1] - 14)), "plaka 94.5%", fill="#38bdf8")
        return annotated, [
            {"sinif": "yuz", "guven": 91.8},
            {"sinif": "plaka", "guven": 94.5},
        ]


@app.get("/")
async def index():
    return FileResponse("static/index.html")


@app.post("/api/restore")
async def restore_image(file: UploadFile = File(...)):
    start_time = time.perf_counter()

    contents = await file.read()
    lr_img = Image.open(io.BytesIO(contents)).convert("RGB")
    in_w, in_h = lr_img.size

    if gan_loaded:
        # Colab'daki normalizasyon [-1, 1] ise: tensor = tensor * 2.0 - 1.0
        lr_tensor = to_tensor(lr_img).unsqueeze(0).to(device)
        with torch.no_grad():
            sr_tensor = generator(lr_tensor)
            # Colab'daki normalizasyon [-1, 1] ise: sr_tensor = (sr_tensor + 1.0) / 2.0
            sr_tensor = torch.clamp(sr_tensor.squeeze(0).cpu(), 0.0, 1.0)
        sr_img = to_pil(sr_tensor)
    else:
        # Test Modu: 2x büyütme + keskinleştirme simülasyonu
        sr_img = lr_img.resize((in_w * 2, in_h * 2), Image.Resampling.BICUBIC)
        sr_img = sr_img.filter(ImageFilter.UnsharpMask(radius=2, percent=150, threshold=3))

    out_w, out_h = sr_img.size

    # Karşılaştırma slider'ı için LR görselini SR boyutuna eşitle (piksel hizası için)
    lr_display = lr_img.resize((out_w, out_h), Image.Resampling.NEAREST)

    lr_yolo_img, lr_detections = run_yolo_or_mock(lr_display, is_restored=False)
    sr_yolo_img, sr_detections = run_yolo_or_mock(sr_img, is_restored=True)

    elapsed_ms = round((time.perf_counter() - start_time) * 1000, 1)

    return JSONResponse(
        {
            "mode": "production" if (gan_loaded and yolo_loaded) else "mock",
            "input_res": f"{in_w}x{in_h}",
            "output_res": f"{out_w}x{out_h}",
            "inference_ms": elapsed_ms,
            "lr_image": pil_to_base64(lr_display),
            "sr_image": pil_to_base64(sr_img),
            "lr_yolo_image": pil_to_base64(lr_yolo_img),
            "sr_yolo_image": pil_to_base64(sr_yolo_img),
            "detections": {
                "lr": lr_detections,
                "sr": sr_detections,
            },
        }
    )