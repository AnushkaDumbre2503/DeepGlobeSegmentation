import torch
import cv2
import numpy as np
import segmentation_models_pytorch as smp
import matplotlib.pyplot as plt

# --- CONFIGURATION ---
MODEL_PATH = './output/unet_deepglobe_final.pth'
# Put a path to a test image here (you can grab one from the downloaded folder)
TEST_IMAGE_PATH = 'REPLACE_WITH_PATH_TO_A_SATELLITE_JPG' 

CLASS_NAMES = ['Urban', 'Agriculture', 'Rangeland', 'Forest', 'Water', 'Barren', 'Unknown']
CLASS_COLORS = {
    'Urban': (0, 255, 255),       
    'Agriculture': (255, 255, 0), 
    'Rangeland': (255, 0, 255),   
    'Forest': (0, 255, 0),        
    'Water': (0, 0, 255),         
    'Barren': (255, 255, 255),    
    'Unknown': (0, 0, 0)          
}
ENCODER = 'resnet50'
def load_model():
    model = smp.Unet(encoder_name=ENCODER, classes=7, activation=None)
    model.load_state_dict(torch.load(MODEL_PATH, map_location='cpu')) # Use 'cpu' for inference safely
    model.eval()
    return model

def calculate_area_and_highlight(model, image_path, target_class):
    # 1. Load Image
    image = cv2.imread(image_path)
    if image is None: return "Image not found."
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # 2. Resize to standard size for inference (e.g. 1024x1024)
    # This prevents memory issues on huge satellite images
    input_size = (1024, 1024)
    img_resized = cv2.resize(image, input_size)
    
    # 3. Predict
    img_tensor = torch.from_numpy(img_resized).permute(2, 0, 1).float() / 255.0
    img_tensor = img_tensor.unsqueeze(0) # Add batch dim
    
    with torch.no_grad():
        output = model(img_tensor)
        pred_mask = torch.argmax(output, dim=1).squeeze().numpy()
        
    # Resize mask back to original image size for accurate Area Calc
    pred_mask = cv2.resize(pred_mask.astype('uint8'), (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)

    # 4. Process Query
    if target_class not in CLASS_NAMES: return "Class not found."
    class_id = CLASS_NAMES.index(target_class)
    
    # Binary mask for specific class
    target_mask = (pred_mask == class_id).astype(np.uint8)
    
    # 5. Calculate Area (50cm GSD -> 0.25 sq meters per pixel)
    pixel_count = np.sum(target_mask)
    area_sq_m = pixel_count * 0.25
    
    print(f"--- {target_class.upper()} ---")
    print(f"Area: {area_sq_m:.2f} m²")
    
    # 6. Visualize
    color = CLASS_COLORS[target_class]
    overlay = np.zeros_like(image)
    overlay[:] = color
    
    # Blend only where mask is 1
    overlay = cv2.bitwise_and(overlay, overlay, mask=target_mask)
    result = cv2.addWeighted(image, 0.7, overlay, 0.3, 0)
    
    plt.figure(figsize=(10, 5))
    plt.subplot(1,2,1); plt.imshow(image); plt.title("Original")
    plt.subplot(1,2,2); plt.imshow(result); plt.title(f"Highlight: {target_class}")
    plt.show()

# --- RUN ---
if __name__ == "__main__":
    unet = load_model()
    # Ask user for input
    cls = input(f"Enter class ({CLASS_NAMES}): ")
    calculate_area_and_highlight(unet, TEST_IMAGE_PATH, cls)