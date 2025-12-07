import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

class DeepGlobeDataset(Dataset):
    def __init__(self, data_dir, patch_size=256, transform=None):
        """
        data_dir: The path where Kaggle downloaded the 'train' folder.
                  It contains BOTH images (*_sat.jpg) and masks (*_mask.png).
        """
        self.data_dir = data_dir
        self.patch_size = patch_size
        self.transform = transform
        
        # 1. Filter specifically for Satellite Images
        all_files = os.listdir(data_dir)
        self.images = [f for f in all_files if f.endswith('_sat.jpg')]
        
        # 2. Define Color Map (RGB -> Class ID)
        self.color_map = {
            (0, 255, 255): 0,   # Urban (Cyan)
            (255, 255, 0): 1,   # Agriculture (Yellow)
            (255, 0, 255): 2,   # Rangeland (Purple/Pink)
            (0, 255, 0): 3,     # Forest (Green)
            (0, 0, 255): 4,     # Water (Blue)
            (255, 255, 255): 5, # Barren (White)
            (0, 0, 0): 6        # Unknown (Black)
        }

    def rgb_to_mask(self, rgb_image):
        # Create empty mask initialized to 'Unknown' (6)
        label_mask = np.full(rgb_image.shape[:2], 6, dtype=np.longlong)
        for rgb_val, class_id in self.color_map.items():
            matches = np.all(rgb_image == rgb_val, axis=-1)
            label_mask[matches] = class_id
        return label_mask

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        # Load Image
        img_name = self.images[idx]
        img_path = os.path.join(self.data_dir, img_name)
        
        # Load Matching Mask
        # Kaggle naming convention: "1234_sat.jpg" -> "1234_mask.png"
        mask_name = img_name.replace("_sat.jpg", "_mask.png")
        mask_path = os.path.join(self.data_dir, mask_name)
        
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        mask = cv2.imread(mask_path)
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2RGB)
        
        # --- Random Patching (Crop small piece) ---
        h, w, _ = image.shape
        # Safety check: if image is smaller than patch, resize it up
        if h < self.patch_size or w < self.patch_size:
            image = cv2.resize(image, (self.patch_size, self.patch_size))
            mask = cv2.resize(mask, (self.patch_size, self.patch_size), interpolation=cv2.INTER_NEAREST)
            crop_img = image
            crop_mask_rgb = mask
        else:
            start_x = np.random.randint(0, w - self.patch_size)
            start_y = np.random.randint(0, h - self.patch_size)
            end_x = start_x + self.patch_size
            end_y = start_y + self.patch_size
            
            crop_img = image[start_y:end_y, start_x:end_x]
            crop_mask_rgb = mask[start_y:end_y, start_x:end_x]
        
        # Convert RGB Mask -> Class IDs
        label_mask = self.rgb_to_mask(crop_mask_rgb)
        
        # Transform to Tensors
        # Image: (H, W, 3) -> (3, H, W) and normalized 0-1
        img_tensor = torch.from_numpy(crop_img).permute(2, 0, 1).float() / 255.0
        mask_tensor = torch.from_numpy(label_mask).long()
        
        return img_tensor, mask_tensor