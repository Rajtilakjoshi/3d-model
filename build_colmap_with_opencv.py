import os
import sqlite3
import numpy as np
import cv2
from pathlib import Path

def image_ids_to_pair_id(image_id1, image_id2):
    if image_id1 > image_id2:
        image_id1, image_id2 = image_id2, image_id1
    return image_id1 * 2147483647 + image_id2

class ColmapDatabase:
    def __init__(self, db_path):
        self.db_path = db_path
        self.conn = sqlite3.connect(db_path)
        self.create_tables()

    def create_tables(self):
        cursor = self.conn.cursor()
        cursor.execute("CREATE TABLE IF NOT EXISTS cameras (camera_id INTEGER PRIMARY KEY, model INTEGER, width INTEGER, height INTEGER, params BLOB, prior_focal_length INTEGER)")
        cursor.execute("CREATE TABLE IF NOT EXISTS images (image_id INTEGER PRIMARY KEY, name TEXT, camera_id INTEGER, prior_qw REAL, prior_qx REAL, prior_qy REAL, prior_qz REAL, prior_tx REAL, prior_ty REAL, prior_tz REAL)")
        cursor.execute("CREATE TABLE IF NOT EXISTS keypoints (image_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, data BLOB)")
        cursor.execute("CREATE TABLE IF NOT EXISTS descriptors (image_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, data BLOB)")
        cursor.execute("CREATE TABLE IF NOT EXISTS matches (pair_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, data BLOB)")
        cursor.execute("CREATE TABLE IF NOT EXISTS two_view_geometries (pair_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, data BLOB, config INTEGER, F BLOB, E BLOB, H BLOB)")
        self.conn.commit()

    def add_camera(self, camera_id, model, width, height, params):
        cursor = self.conn.cursor()
        cursor.execute("INSERT INTO cameras VALUES (?, ?, ?, ?, ?, ?)", (camera_id, model, width, height, np.array(params, dtype=np.float64).tobytes(), 1))
        self.conn.commit()

    def add_image(self, image_id, name, camera_id):
        cursor = self.conn.cursor()
        cursor.execute("INSERT INTO images (image_id, name, camera_id) VALUES (?, ?, ?)", (image_id, name, camera_id))
        self.conn.commit()

    def add_keypoints(self, image_id, keypoints):
        cursor = self.conn.cursor()
        kp_data = np.zeros((len(keypoints), 4), dtype=np.float32)
        for i, kp in enumerate(keypoints):
            kp_data[i] = [kp.pt[0], kp.pt[1], kp.size, kp.angle]
        cursor.execute("INSERT INTO keypoints VALUES (?, ?, ?, ?)", (image_id, len(keypoints), 4, kp_data.tobytes()))
        self.conn.commit()

    def add_matches(self, image_id1, image_id2, matches):
        if len(matches) == 0: return
        cursor = self.conn.cursor()
        pair_id = image_ids_to_pair_id(image_id1, image_id2)
        match_data = np.zeros((len(matches), 2), dtype=np.uint32)
        for i, m in enumerate(matches):
            if image_id1 < image_id2:
                match_data[i] = [m.queryIdx, m.trainIdx]
            else:
                match_data[i] = [m.trainIdx, m.queryIdx]
        cursor.execute("INSERT INTO matches VALUES (?, ?, ?, ?)", (pair_id, len(matches), 2, match_data.tobytes()))
        cursor.execute("INSERT INTO two_view_geometries (pair_id, rows, cols, data, config) VALUES (?, ?, ?, ?, ?)", 
                       (pair_id, len(matches), 2, match_data.tobytes(), 3))
        self.conn.commit()

def run_opencv_matching_fast(images_dir, output_db, max_images=50):
    images_dir = Path(images_dir)
    image_paths = sorted(list(images_dir.glob("*.jpg")))[:max_images]
    
    if os.path.exists(output_db): os.remove(output_db)
    db = ColmapDatabase(output_db)
    
    img0 = cv2.imread(str(image_paths[0]))
    h, w = img0.shape[:2]
    # Use PINHOLE (model 1) or SIMPLE_RADIAL (model 2)
    f = 1.2 * max(h, w)
    db.add_camera(1, 2, w, h, [f, w/2, h/2, 0.0])
    
    sift = cv2.SIFT_create(nfeatures=15000) # Maximum density
    all_kp = []
    all_des = []
    
    print(f"Extracting features for {len(image_paths)} images...")
    for i, path in enumerate(image_paths):
        img = cv2.imread(str(path))
        kp, des = sift.detectAndCompute(img, None)
        all_kp.append(kp)
        all_des.append(des)
        db.add_image(i+1, path.name, 1)
        db.add_keypoints(i+1, kp)
        
    # Use FLANN for speed
    FLANN_INDEX_KDTREE = 1
    index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
    search_params = dict(checks=50)
    flann = cv2.FlannBasedMatcher(index_params, search_params)
    
    print("Matching pairs...")
    for i in range(len(image_paths)):
        for j in range(i + 1, len(image_paths)):
            # Dense matching for consecutive and near frames (i, i+1, i+2)
            # Sparse matching for loop closure (every 5th)
            gap = j - i
            if gap > 2 and (gap % 5 != 0 or gap > 20): continue
            
            if all_des[i] is None or all_des[j] is None: continue
            
            matches = flann.knnMatch(all_des[i], all_des[j], k=2)
            good = [m for m, n in matches if m.distance < 0.8 * n.distance]
            
            if len(good) > 50:
                pts1 = np.float32([all_kp[i][m.queryIdx].pt for m in good])
                pts2 = np.float32([all_kp[j][m.trainIdx].pt for m in good])
                _, mask = cv2.findFundamentalMat(pts1, pts2, cv2.FM_RANSAC, 4.0)
                if mask is not None:
                    final_matches = [good[k] for k in range(len(good)) if mask[k].ravel() == 1]
                    if len(final_matches) > 40:
                        db.add_matches(i+1, j+1, final_matches)
        print(f"Matched image {i+1}/{len(image_paths)}")

if __name__ == "__main__":
    run_opencv_matching_fast("Truck-2_Cleaned", "opencv_matches.db", max_images=60)
    print("Database built successfully!")
