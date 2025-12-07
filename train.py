import os
import torch
import kagglehub
from torch.utils.data import DataLoader
import segmentation_models_pytorch as smp
import torch.optim as optim
import torch.nn as nn
from tqdm import tqdm
from dataset_loader import DeepGlobeDataset  # Importing from our file above

# --- 1. DOWNLOAD DATA ---
print("Downloading DeepGlobe dataset via KaggleHub...")
dataset_root = kagglehub.dataset_download("balraj98/deepglobe-land-cover-classification-dataset")
print(f"Data downloaded to: {dataset_root}")

# Find the 'train' folder (usually inside the download path)
# The dataset structure is often: root/train/ (containing both images and masks)
train_dir = os.path.join(dataset_root, "train")

if not os.path.exists(train_dir):
    # Fallback if structure is different, sometimes it's directly in root
    print("Subfolder 'train' not found, checking root...")
    train_dir = dataset_root

print(f"Training on files in: {train_dir}")

# --- 2. CONFIGURATION ---
# 1. HYPERPARAMETERS
ENCODER = 'resnet50'      # <--- CHANGED from resnet34
ENCODER_WEIGHTS = 'imagenet'
CLASSES = 7 
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# SAFETY WARNING: ResNet50 is heavy. 
# If you get "CUDA Out of Memory", change this to 4 or 2.
BATCH_SIZE = 4            # <--- LOWERED from 8 (recommended start)
LR = 0.0001
EPOCHS = 10      # Increase to 20 or 30 for better results

# --- 3. DATA & MODEL ---
train_dataset = DeepGlobeDataset(data_dir=train_dir, patch_size=256)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)

model = smp.Unet(
    encoder_name=ENCODER, 
    encoder_weights=ENCODER_WEIGHTS, 
    in_channels=3, 
    classes=CLASSES, 
    activation=None
)
model.to(DEVICE)

# --- 4. TRAINING LOOP ---
loss_fn = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LR)

print(f"Starting training on {DEVICE}...")

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0
    loop = tqdm(train_loader, leave=True)
    
    for images, masks in loop:
        images = images.to(DEVICE)
        masks = masks.to(DEVICE)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = loss_fn(outputs, masks)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        loop.set_description(f"Epoch [{epoch+1}/{EPOCHS}]")
        loop.set_postfix(loss=loss.item())

    # Save Checkpoint
    if (epoch + 1) % 5 == 0:
        torch.save(model.state_dict(), f"./output/unet_deepglobe_epoch{epoch+1}.pth")

print("Training finished.")
final_path = "./output/unet_deepglobe_final.pth"
torch.save(model.state_dict(), final_path)
print(f"Model saved to {final_path}")