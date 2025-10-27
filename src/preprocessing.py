import os
import shutil
from pathlib import Path
import re

def organize_document_images():
    RAW_DIR = "data/raw"
    PROCESSED_DIR = "data/processed"
    FRONT_DIR = os.path.join(PROCESSED_DIR, "front")
    BACK_DIR = os.path.join(PROCESSED_DIR, "back")
    
    for directory in [PROCESSED_DIR, FRONT_DIR, BACK_DIR]:
        Path(directory).mkdir(parents=True, exist_ok=True)
    
    image_extensions = {'.jpg', '.jpeg', '.png', '.tiff', '.tif', '.bmp', '.gif'}
    all_files = [f for f in os.listdir(RAW_DIR) if os.path.isfile(os.path.join(RAW_DIR, f))]
    image_files = [f for f in all_files if Path(f).suffix.lower() in image_extensions]
    
    print(f"Found {len(image_files)} image files in {RAW_DIR}")
    
    front_files = []
    back_files = []
    unknown_files = []
    
    for filename in image_files:
        filename_lower = filename.lower()
        
        if any(pattern in filename_lower for pattern in ['front', 'recto', 'face', '_f_', '-f-']):
            front_files.append(filename)
        elif any(pattern in filename_lower for pattern in ['back', 'rear', 'verso', '_b_', '-b-', 'reverse']):
            back_files.append(filename)
        else:
            unknown_files.append(filename)
    
    print(f"Detected {len(front_files)} front files, {len(back_files)} back files, {len(unknown_files)} unknown files")
    
    front_counter = 1
    for filename in front_files:
        file_ext = Path(filename).suffix
        new_name = f"front_{front_counter}{file_ext}"
        src_path = os.path.join(RAW_DIR, filename)
        dst_path = os.path.join(FRONT_DIR, new_name)
        shutil.copy2(src_path, dst_path)
        print(f"Front: {filename} -> {new_name}")
        front_counter += 1
    
    back_counter = 1
    for filename in back_files:
        file_ext = Path(filename).suffix
        new_name = f"back_{back_counter}{file_ext}"
        src_path = os.path.join(RAW_DIR, filename)
        dst_path = os.path.join(BACK_DIR, new_name)
        shutil.copy2(src_path, dst_path)
        print(f"Back: {filename} -> {new_name}")
        back_counter += 1
    
    processed_unknowns = set()
    
    for filename in unknown_files:
        if filename in processed_unknowns:
            continue
            
        uuid_pattern = r'([a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12})'
        doc_id_pattern = r'([A-Z0-9]{6,15})'
        
        file_stem = Path(filename).stem
        uuid_match = re.search(uuid_pattern, file_stem, re.IGNORECASE)
        doc_id_match = re.search(doc_id_pattern, file_stem)
        
        if uuid_match:
            doc_id = uuid_match.group(1)
            pair_candidates = [f for f in unknown_files if doc_id in f and f != filename]
        elif doc_id_match:
            doc_id = doc_id_match.group(1)
            pair_candidates = [f for f in unknown_files if doc_id in f and f != filename]
        else:
            pair_candidates = []
        
        if len(pair_candidates) == 1:
            pair_file = pair_candidates[0]
            
            file_ext = Path(filename).suffix
            front_name = f"front_{front_counter}{file_ext}"
            shutil.copy2(os.path.join(RAW_DIR, filename), os.path.join(FRONT_DIR, front_name))
            print(f"Paired Front: {filename} -> {front_name}")
            front_counter += 1
            
            pair_ext = Path(pair_file).suffix
            back_name = f"back_{back_counter}{pair_ext}"
            shutil.copy2(os.path.join(RAW_DIR, pair_file), os.path.join(BACK_DIR, back_name))
            print(f"Paired Back: {pair_file} -> {back_name}")
            back_counter += 1
            
            processed_unknowns.add(filename)
            processed_unknowns.add(pair_file)
            
        else:
            filepath = os.path.join(RAW_DIR, filename)
            detected_side = detect_image_side_simple(filepath)
            
            if detected_side == 'front':
                new_name = f"front_{front_counter}{Path(filename).suffix}"
                shutil.copy2(filepath, os.path.join(FRONT_DIR, new_name))
                print(f"Detected Front: {filename} -> {new_name}")
                front_counter += 1
            else:
                new_name = f"back_{back_counter}{Path(filename).suffix}"
                shutil.copy2(filepath, os.path.join(BACK_DIR, new_name))
                print(f"Detected Back: {filename} -> {new_name}")
                back_counter += 1
            
            processed_unknowns.add(filename)
    
    remaining_files = [f for f in unknown_files if f not in processed_unknowns]
    for filename in remaining_files:
        new_name = f"front_{front_counter}{Path(filename).suffix}"
        shutil.copy2(os.path.join(RAW_DIR, filename), os.path.join(FRONT_DIR, new_name))
        print(f"Default Front: {filename} -> {new_name}")
        front_counter += 1
    
    print(f"\nOrganization complete!")
    print(f"Total front images: {front_counter - 1}")
    print(f"Total back images: {back_counter - 1}")
    print(f"Front images saved to: {FRONT_DIR}")
    print(f"Back images saved to: {BACK_DIR}")

def detect_image_side_simple(filepath):
    try:
        filename = Path(filepath).name.lower()
        
        front_indicators = [
            'front', 'recto', 'face', 'f_', '-f', 'frontal',
            'identity', 'photo', 'picture', 'portrait'
        ]
        
        back_indicators = [
            'back', 'rear', 'verso', 'b_', '-b', 'reverse',
            'mrz', 'machine', 'readable', 'zone', 'barcode',
            'strip', 'signature'
        ]
        
        front_score = sum(1 for indicator in front_indicators if indicator in filename)
        back_score = sum(1 for indicator in back_indicators if indicator in filename)
        
        if back_score > front_score:
            return 'back'
        else:
            return 'front'
            
    except Exception as e:
        print(f"Error detecting side for {filepath}: {e}")
        return 'front'

if __name__ == "__main__":
    if not os.path.exists("data/raw"):
        print("Error: 'data/raw' directory does not exist!")
        print("Please create the directory and add your image files.")
    else:
        organize_document_images()