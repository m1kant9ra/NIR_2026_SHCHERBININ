import os
import torch
import numpy as np
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from transformers import CLIPSegProcessor, CLIPSegForImageSegmentation
import torch.nn.functional as F
from sklearn.model_selection import train_test_split

# ======================================================
# НАСТРОЙКИ
# ======================================================

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

IMAGE_DIR = "data/images"
MASK_DIR = "data/masks"

TEXT_PROMPT = "eyes"

BATCH_SIZE = 2
EPOCHS = 5
LR = 1e-4   # безопасный LR

TARGET_SIZE = 352  # CLIPSeg стандарт

# ======================================================
# МОДЕЛЬ
# ======================================================

processor = CLIPSegProcessor.from_pretrained("CIDAS/clipseg-rd64-refined")
model = CLIPSegForImageSegmentation.from_pretrained("CIDAS/clipseg-rd64-refined")

model.to(DEVICE)

# Замораживаем CLIP-энкодеры
for param in model.clip.parameters():
    param.requires_grad = False

# ======================================================
# DATASET
# ======================================================

class EyeDataset(Dataset):
    def __init__(self, image_files):
        self.image_files = image_files

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        filename = self.image_files[idx]

        # -------- IMAGE --------
        image = Image.open(os.path.join(IMAGE_DIR, filename)).convert("RGB")

        inputs = processor(
            text=[TEXT_PROMPT],
            images=[image],
            return_tensors="pt"
        )

        # Убираем batch dimension
        pixel_values = inputs["pixel_values"].squeeze(0)
        input_ids = inputs["input_ids"].squeeze(0)
        attention_mask = inputs["attention_mask"].squeeze(0)

        # -------- MASK --------
        mask_path = os.path.join(MASK_DIR, filename.replace(".jpg", ".png"))
        mask = Image.open(mask_path).convert("L")

        # Ресайз маски к фиксированному размеру
        mask = mask.resize((TARGET_SIZE, TARGET_SIZE))

        mask = np.array(mask) / 255.0
        mask = torch.tensor(mask, dtype=torch.float32)
        mask = mask.unsqueeze(0)  # [1, H, W]

        return {
            "pixel_values": pixel_values,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "mask": mask
        }

# ======================================================
# ДАННЫЕ
# ======================================================

all_images = os.listdir(IMAGE_DIR)
train_files, val_files = train_test_split(all_images, test_size=0.3, random_state=42)

train_dataset = EyeDataset(train_files)
val_dataset = EyeDataset(val_files)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=1)

optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

# ======================================================
# ОБУЧЕНИЕ
# ======================================================

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0

    for batch in train_loader:

        pixel_values = batch["pixel_values"].to(DEVICE)
        input_ids = batch["input_ids"].to(DEVICE)
        attention_mask = batch["attention_mask"].to(DEVICE)
        masks = batch["mask"].to(DEVICE)  # [B,1,H,W]

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values
        )

        logits = outputs.logits  # [B,1,H,W] или [B,H,W]

        # Если logits без канала — добавим его
        if logits.dim() == 3:
            logits = logits.unsqueeze(1)

        # Подгоняем маску к размеру logits
        masks_resized = F.interpolate(
            masks,
            size=logits.shape[-2:],
            mode="bilinear",
            align_corners=False
        )

        loss = F.binary_cross_entropy_with_logits(
            logits,
            masks_resized
        )

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1}/{EPOCHS}, Loss: {total_loss/len(train_loader):.4f}")

# ======================================================
# СОХРАНЕНИЕ
# ======================================================

torch.save(model.state_dict(), "clipseg_finetuned.pth")
print("Training complete.")
