import base64
import io
import os
import time
import torch
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from torchvision import transforms
from ultralytics import YOLO

from model_mimari import Generator

app = FastAPI(title="Güvenlik Kamerası Görüntü Restorasyonu")
app.mount("/static", StaticFiles(directory="static"), name="static")

os.makedirs("models", exist_ok=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

GAN_WEIGHTS = "models/en_iyi_generator_final.pth"
COCO_YOLO_WEIGHTS = "models/yolov8m.pt"
CUSTOM_YOLO_WEIGHTS = "models/best.pt"

# 1. GAN Modeli (12 ResidualBlock + PixelShuffle, Tanh çıktısı [-1, 1])
gan_loaded = False
generator = Generator(num_res_blocks=12).to(device)
if os.path.exists(GAN_WEIGHTS):
    generator.load_state_dict(torch.load(GAN_WEIGHTS, map_location=device))
    generator.eval()
    gan_loaded = True
    print(f"[BİLGİ] Gerçek GAN ağırlıkları yüklendi: {GAN_WEIGHTS} ({device})")
else:
    print(f"[BİLGİ] GAN ağırlığı henüz yok ({GAN_WEIGHTS}), test büyütmesi aktif.")

# 2. Standart YOLOv8m Modeli (80 COCO sınıfı - yoksa otomatik indirir)
coco_loaded = False
coco_model = None
try:
    coco_model = YOLO(COCO_YOLO_WEIGHTS)
    coco_loaded = True
    print(f"[BİLGİ] Standart YOLOv8m (80 COCO sınıfı) yüklendi: {COCO_YOLO_WEIGHTS}")
except Exception as e:
    print(f"[UYARI] Standart YOLOv8m yüklenemedi: {e}")

# 3. Özel YOLOv8m Modeli (yuz ve plaka)
custom_yolo_loaded = False
custom_yolo_model = None
if os.path.exists(CUSTOM_YOLO_WEIGHTS):
    custom_yolo_model = YOLO(CUSTOM_YOLO_WEIGHTS)
    custom_yolo_loaded = True
    print(f"[BİLGİ] Özel YOLOv8m (yüz/plaka) yüklendi: {CUSTOM_YOLO_WEIGHTS}")
else:
    print(f"[BİLGİ] Özel YOLO ağırlığı henüz yok ({CUSTOM_YOLO_WEIGHTS}), şimdilik sadece COCO çalışacak.")

to_tensor = transforms.ToTensor()
to_pil = transforms.ToPILImage()


def pil_to_base64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{encoded}"


def get_font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def draw_detections(base_img: Image.Image, detections: list) -> Image.Image:
    annotated = base_img.copy()
    draw = ImageDraw.Draw(annotated)
    w, h = annotated.size

    line_w = max(2, min(w, h) // 180)
    font_size = max(12, min(w, h) // 36)
    font = get_font(font_size)

    color_map = {
        "yuz": "#10b981",    # Yeşil
        "plaka": "#f59e0b",  # Turuncu
    }

    for det in detections:
        x1, y1, x2, y2 = det["box"]
        label_text = f"{det['sinif']} {det['guven']:.1f}%"
        color = color_map.get(det["sinif"], "#38bdf8")  # COCO sınıfları mavi

        draw.rectangle([x1, y1, x2, y2], outline=color, width=line_w)

        bbox = draw.textbbox((0, 0), label_text, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        ty = y1 - th - 6 if y1 - th - 6 >= 0 else y1 + 2
        tx = max(0, min(x1, w - tw - 6))
        draw.rectangle([tx, ty, tx + tw + 6, ty + th + 4], fill=color)
        draw.text((tx + 3, ty + 2), label_text, fill="#0b0f19", font=font)

    return annotated


def run_dual_yolo(infer_img: Image.Image, draw_base: Image.Image, conf: float = 0.25):
    raw_detections = []

    # A) Standart 80 COCO sınıfı
    if coco_loaded and coco_model is not None:
        res_coco = coco_model.predict(infer_img, conf=conf, verbose=False)[0]
        for box in res_coco.boxes:
            cls_id = int(box.cls[0].item())
            score = round(float(box.conf[0].item()) * 100, 1)
            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
            label = res_coco.names.get(cls_id, str(cls_id))
            raw_detections.append({
                "sinif": label,
                "guven": score,
                "kaynak": "coco",
                "box": [x1, y1, x2, y2],
            })

    # B) Özel yüz ve plaka sınıfları
    if custom_yolo_loaded and custom_yolo_model is not None:
        res_custom = custom_yolo_model.predict(infer_img, conf=conf, verbose=False)[0]
        for box in res_custom.boxes:
            cls_id = int(box.cls[0].item())
            score = round(float(box.conf[0].item()) * 100, 1)
            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
            label = res_custom.names.get(cls_id, str(cls_id))
            raw_detections.append({
                "sinif": label,
                "guven": score,
                "kaynak": "ozel",
                "box": [x1, y1, x2, y2],
            })

    # Önce özel (yuz/plaka), sonra COCO; kendi içinde yüksek güvenden düşüğe sırala
    raw_detections.sort(key=lambda d: (0 if d["kaynak"] == "ozel" else 1, -d["guven"]))

    annotated_img = draw_detections(draw_base, raw_detections)
    public_detections = [
        {"sinif": d["sinif"], "guven": d["guven"], "kaynak": d["kaynak"]}
        for d in raw_detections
    ]
    return annotated_img, public_detections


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
        # DinamikBozulmaDataset ile birebir aynı [-1, 1] aralığı
        lr_tensor = (to_tensor(lr_img) * 2.0 - 1.0).unsqueeze(0).to(device)
        with torch.no_grad():
            sr_tensor = generator(lr_tensor)
            # Tanh çıktısını [-1, 1] -> [0, 1] aralığına çevir
            sr_tensor = (sr_tensor.squeeze(0).cpu() + 1.0) / 2.0
            sr_tensor = torch.clamp(sr_tensor, 0.0, 1.0)
        sr_img = to_pil(sr_tensor)
    else:
        # GAN ağırlığı henüz yoksa test için 2x büyütme simülasyonu
        sr_img = lr_img.resize((in_w * 2, in_h * 2), Image.Resampling.BICUBIC)
        sr_img = sr_img.filter(ImageFilter.UnsharpMask(radius=2, percent=150, threshold=3))

    out_w, out_h = sr_img.size

    # Slider hizalaması için piksel koruyan NEAREST, adil YOLO tespiti için BICUBIC
    lr_display = lr_img.resize((out_w, out_h), Image.Resampling.NEAREST)
    lr_for_yolo = lr_img.resize((out_w, out_h), Image.Resampling.BICUBIC)

    lr_yolo_img, lr_detections = run_dual_yolo(lr_for_yolo, lr_display)
    sr_yolo_img, sr_detections = run_dual_yolo(sr_img, sr_img)

    elapsed_ms = round((time.perf_counter() - start_time) * 1000, 1)

    if gan_loaded and coco_loaded and custom_yolo_loaded:
        mode = "production"
    elif gan_loaded or coco_loaded or custom_yolo_loaded:
        mode = "partial"
    else:
        mode = "mock"

    return JSONResponse(
        {
            "mode": mode,
            "status": {
                "gan": gan_loaded,
                "coco": coco_loaded,
                "custom_yolo": custom_yolo_loaded,
            },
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