import torch
import numpy as np
from PIL import Image
import os
from transformers import CLIPSegProcessor, CLIPSegForImageSegmentation

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

os.makedirs("outputs", exist_ok=True)

# ==============================
# Загрузка модели (предобученная)
# ==============================
processor = CLIPSegProcessor.from_pretrained("CIDAS/clipseg-rd64-refined")

model = CLIPSegForImageSegmentation.from_pretrained(
    "CIDAS/clipseg-rd64-refined"
)
model.to(DEVICE)
model.eval()

# ==============================
# Загрузка изображения
# ==============================
image = Image.open("image.jpg").convert("RGB")

# ==============================
# Загрузка Ground Truth маски
# ==============================
gt_mask = Image.open("image_mask.png").convert("L")
gt_mask = gt_mask.resize(image.size)
gt_mask = np.array(gt_mask) / 255.0
gt_mask = (gt_mask > 0.5).astype(np.float32)

# ==============================
# Подготовка входа
# ==============================
inputs = processor(
    text=["car"],
    images=[image],
    return_tensors="pt"
)

inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

# ==============================
# Предсказание
# ==============================
with torch.no_grad():
    outputs = model(**inputs)

mask = torch.sigmoid(outputs.logits).squeeze().cpu().numpy()

# Приведение к размеру изображения
mask_img = Image.fromarray((mask * 255).astype(np.uint8))
mask_resized = mask_img.resize(image.size, resample=Image.BILINEAR)
mask = np.array(mask_resized) / 255.0

# ==============================
# Функция IoU
# ==============================
def compute_iou(pred_mask, true_mask, threshold=0.5):
    pred_binary = (pred_mask > threshold).astype(np.float32)

    intersection = np.sum(pred_binary * true_mask)
    union = np.sum(pred_binary) + np.sum(true_mask) - intersection

    return (intersection + 1e-6) / (union + 1e-6)

# ==============================
# Вычисление IoU
# ==============================
iou = compute_iou(mask, gt_mask)

print(f"IoU (Pretrained CLIPSeg): {iou:.4f}")

# ==============================
# Сохранение изображений
# ==============================
image.save("outputs/original.png")

Image.fromarray((mask * 255).astype(np.uint8)).save("outputs/mask.png")

# ==============================
# Корректный overlay
# ==============================
image_np = np.array(image)

color_mask = np.zeros_like(image_np)
color_mask[..., 0] = (mask * 255).astype(np.uint8)

alpha = 0.5

overlay = (
    image_np.astype(np.float32) * (1 - alpha)
    + color_mask.astype(np.float32) * alpha
)

overlay = np.clip(overlay, 0, 255).astype(np.uint8)

overlay_img = Image.fromarray(overlay)
overlay_img.save("outputs/overlay.png")

print("Все результаты сохранены в папке outputs/")