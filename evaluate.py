
import torch
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from transformers import CLIPSegProcessor, CLIPSegForImageSegmentation
import os
import pandas as pd

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ==============================
# Создание папки для результатов
# ==============================
os.makedirs("outputs", exist_ok=True)

# ==============================
# Загрузка процессора и моделей
# ==============================
processor = CLIPSegProcessor.from_pretrained("CIDAS/clipseg-rd64-refined")

# Fine-tuned модель
model_ft = CLIPSegForImageSegmentation.from_pretrained("CIDAS/clipseg-rd64-refined")
model_ft.load_state_dict(torch.load("clipseg_finetuned.pth", map_location=DEVICE))
model_ft.to(DEVICE)
model_ft.eval()

# Оригинальная модель
model_orig = CLIPSegForImageSegmentation.from_pretrained("CIDAS/clipseg-rd64-refined")
model_orig.to(DEVICE)
model_orig.eval()

# ==============================
# Загрузка тестового изображения
# ==============================
image_path = "data/test2.jpg"
image = Image.open(image_path).convert("RGB")

# ==============================
# Загрузка Ground Truth маски
# ==============================
gt_mask_path = "data/test2_mask.png"
gt_mask_img = Image.open(gt_mask_path).convert("L")
gt_mask_img = gt_mask_img.resize(image.size)
gt_mask = np.array(gt_mask_img) / 255.0
gt_mask = (gt_mask > 0.5).astype(np.float32)

# ==============================
# Подготовка входа
# ==============================
inputs = processor(text=["eyes"], images=[image], return_tensors="pt")
inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

# ==============================
# Функция получения маски
# ==============================
def get_mask(model, inputs, orig_size):
    with torch.no_grad():
        outputs = model(**inputs)

    mask = torch.sigmoid(outputs.logits).squeeze().cpu().numpy()

    mask_img = Image.fromarray((mask * 255).astype(np.uint8))
    mask_resized = mask_img.resize(orig_size, resample=Image.BILINEAR)
    mask_resized_np = np.array(mask_resized) / 255.0

    return mask_resized_np

# ==============================
# Функция IoU
# ==============================
def compute_iou(pred_mask, true_mask, threshold=0.3):
    pred_binary = (pred_mask > threshold).astype(np.float32)

    intersection = np.sum(pred_binary * true_mask)
    union = np.sum(pred_binary) + np.sum(true_mask) - intersection

    iou = (intersection + 1e-6) / (union + 1e-6)
    return iou

# ==============================
# Функция сохранения overlay
# ==============================
def save_overlay(image, mask, filename):
    image_np = np.array(image)

    red_layer = np.zeros_like(image_np)
    red_layer[..., 0] = (mask * 255).astype(np.uint8)

    alpha = 0.5
    overlay = np.clip(
        image_np * (1 - alpha) + red_layer * alpha,
        0,
        255
    ).astype(np.uint8)

    overlay_img = Image.fromarray(overlay)
    overlay_img.save(filename, dpi=(300, 300))

# ==============================
# Получение масок
# ==============================
mask_orig = get_mask(model_orig, inputs, image.size)
mask_ft = get_mask(model_ft, inputs, image.size)

print("Original mask min/max:", mask_orig.min(), mask_orig.max())
print("Fine-tuned mask min/max:", mask_ft.min(), mask_ft.max())
print("GT unique:", np.unique(gt_mask))

# ==============================
# Вычисление IoU
# ==============================
iou_orig = compute_iou(mask_orig, gt_mask, threshold=0.1)
iou_ft = compute_iou(mask_ft, gt_mask, threshold=0.3)

print(f"Original IoU: {iou_orig:.4f}")
print(f"Fine-tuned IoU: {iou_ft:.4f}")

# ==============================
# Сохранение масок
# ==============================
Image.fromarray((mask_orig * 255).astype(np.uint8)).save("outputs/original_mask.png")
Image.fromarray((mask_ft * 255).astype(np.uint8)).save("outputs/finetuned_mask.png")

# ==============================
# Сохранение overlay
# ==============================
save_overlay(image, mask_orig, "outputs/original_overlay.png")
save_overlay(image, mask_ft, "outputs/finetuned_overlay.png")

# ==============================
# Сохранение сравнительного изображения
# ==============================
# ==============================
# Zero-shot (Original)
# ==============================
plt.figure(figsize=(6,6))
plt.imshow(image)
plt.imshow(mask_orig, cmap="jet", alpha=0.5)
plt.title("CLIPSeg (Zero-shot)")
plt.axis("off")
plt.tight_layout()
plt.savefig("outputs/overlay_zero_shot_matplotlib.png", dpi=300)
plt.close()

# ==============================
# Fine-tuned
# ==============================
plt.figure(figsize=(6,6))
plt.imshow(image)
plt.imshow(mask_ft, cmap="jet", alpha=0.5)
plt.title("CLIPSeg (Fine-tuned)")
plt.axis("off")
plt.tight_layout()
plt.savefig("outputs/overlay_finetuned_matplotlib.png", dpi=300)
plt.close()

# ==============================
# Сохранение результатов в CSV
# ==============================
results = pd.DataFrame({
    "Model": ["Original", "Fine-tuned"],
    "IoU": [iou_orig, iou_ft]
})

results.to_csv("outputs/iou_results.csv", index=False)

print("\nВсе результаты сохранены в папке outputs/")