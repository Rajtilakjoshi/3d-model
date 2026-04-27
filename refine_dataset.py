import cv2
import numpy as np
from pathlib import Path
from rembg import remove, new_session
from PIL import Image
import io
import os
from tqdm import tqdm

def refine_dataset(input_dir, output_dir, max_images=100):
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True, parents=True)
    
    image_paths = sorted(list(input_path.glob("*.jpg")))[:max_images]
    print(f"Refining {len(image_paths)} images...")
    
    # Initialize session once to avoid reloading model in loop
    session = new_session()
    
    # Initialize CLAHE for contrast enhancement
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    
    for i, path in enumerate(tqdm(image_paths)):
        out_name = f"refined_{path.name}"
        out_path = output_path / out_name
        
        # SKIP if already processed
        if out_path.exists():
            continue
            
        # 1. Load image
        img_cv = cv2.imread(str(path))
        if img_cv is None: continue
        
        # Resize to 720p for speed
        h, w = img_cv.shape[:2]
        if h > 720:
            scale = 720 / h
            img_cv = cv2.resize(img_cv, (int(w * scale), 720))
            
        # 2. Convert to PIL for rembg
        is_success, buffer = cv2.imencode(".jpg", img_cv)
        img_bytes = buffer.tobytes()
        
        # 3. Remove Background (Segmentation) using session
        output_bytes = remove(img_bytes, session=session)
        
        # 5. Convert back to CV2 and handle transparency
        img_segment = Image.open(io.BytesIO(output_bytes)).convert("RGBA")
        
        # Create a solid black background
        background = Image.new("RGBA", img_segment.size, (0, 0, 0, 255))
        composite = Image.alpha_composite(background, img_segment).convert("RGB")
        
        final_cv = cv2.cvtColor(np.array(composite), cv2.COLOR_RGB2BGR)
        
        # 6. Enhancement: CLAHE on luminance channel
        lab = cv2.cvtColor(final_cv, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l_enhanced = clahe.apply(l)
        lab_enhanced = cv2.merge((l_enhanced, a, b))
        final_enhanced = cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)
        
        # 7. Sharpening
        kernel = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
        final_sharpened = cv2.filter2D(final_enhanced, -1, kernel)
        
        # 8. Save
        cv2.imwrite(str(out_path), final_sharpened)

if __name__ == "__main__":
    refine_dataset("Truck-2", "Truck-2_Cleaned", max_images=60)
    print("\nDataset refined successfully! Cleaned images are in Truck-2_Cleaned")
