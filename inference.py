import torch
import cv2
import numpy as np
import segmentation_models_pytorch as smp
import matplotlib.pyplot as plt

# --- CONFIGURATION ---
MODEL_PATH = './output/unet_deepglobe_final.pth'
# Put a path to a test image here (you can grab one from the downloaded folder)
TEST_IMAGE_PATH = 'test_img2.jpg' 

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
    
    # 2. Resize for inference
    input_size = (1024, 1024)
    img_resized = cv2.resize(image, input_size)
    
    # 3. Predict
    img_tensor = torch.from_numpy(img_resized).permute(2, 0, 1).float() / 255.0
    img_tensor = img_tensor.unsqueeze(0)
    
    with torch.no_grad():
        output = model(img_tensor)
        pred_mask = torch.argmax(output, dim=1).squeeze().numpy()
        
    # Resize mask back to original size
    pred_mask = cv2.resize(pred_mask.astype('uint8'), (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)

    # 4. Process Query
    if target_class not in CLASS_NAMES: return "Class not found."
    class_id = CLASS_NAMES.index(target_class)
    
    # Create Binary Mask for this specific class
    target_mask = (pred_mask == class_id).astype(np.uint8)
    
    # 5. Calculate Area
    pixel_count = np.sum(target_mask)
    if pixel_count == 0:
        print(f"--- {target_class.upper()} ---")
        print("No area detected for this class.")
        return

    area_sq_m = pixel_count * 0.25
    
    print(f"--- {target_class.upper()} ---")
    print(f"Area: {area_sq_m:.2f} m²")
    
    # 6. IMPROVED VISUALIZATION
    # A. Create the semi-transparent fill
    color = CLASS_COLORS[target_class]
    overlay = np.zeros_like(image)
    overlay[:] = color
    
    # Apply mask to overlay
    overlay = cv2.bitwise_and(overlay, overlay, mask=target_mask)
    
    # Blend: Make color 50% opacity (stronger than before)
    # If pixel is background (0), we keep original image.
    # If pixel is target, we blend.
    output_image = image.copy()
    
    # Find indices where mask is present
    y_indices, x_indices = np.where(target_mask == 1)
    
    # Manual blending only on the target pixels to prevent darkening the rest of the image
    alpha = 0.6 # Transparency factor (0.0 = Invisible, 1.0 = Solid Color)
    for i in range(len(y_indices)):
        y, x = y_indices[i], x_indices[i]
        output_image[y, x] = (alpha * np.array(color) + (1 - alpha) * image[y, x]).astype(np.uint8)

    # B. Add a Solid Border (Contour) to make it POP
    # Find the edges of the mask
    contours, _ = cv2.findContours(target_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    # Draw thick lines (thickness=5) in the class color
    cv2.drawContours(output_image, contours, -1, color, 5)

    # 7. Show Side-by-Side
    plt.figure(figsize=(15, 8))
    
    plt.subplot(1, 3, 1)
    plt.title("Original Image")
    plt.imshow(image)
    plt.axis('off')
    
    plt.subplot(1, 3, 2)
    plt.title("Segmentation Mask (Black/White)")
    plt.imshow(target_mask, cmap='gray') # Debug view: shows exactly what the model sees
    plt.axis('off')

    plt.subplot(1, 3, 3)
    plt.title(f"Highlight: {target_class}")
    plt.imshow(output_image)
    plt.axis('off')
    
    plt.show()
# --- RUN ---
if __name__ == "__main__":
    unet = load_model()
    # Ask user for input
    cls = input(f"Enter class ({CLASS_NAMES}): ")
    calculate_area_and_highlight(unet, TEST_IMAGE_PATH, cls)