import cv2
import numpy as np
import os
import pytesseract
from pathlib import Path
import json
import time
from tqdm import tqdm
import signal
from contextlib import contextmanager
import re

class TimeoutException(Exception):
    pass

@contextmanager
def time_limit(seconds):
    def signal_handler(signum, frame):
        raise TimeoutException("Timed out!")
    signal.signal(signal.SIGALRM, signal_handler)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)

class BatchOCRExtractor:
    def __init__(self):
        self.psm_modes = {
            '3': 'Fully Automatic Page Segmentation',
            '11': 'Sparse Text', 
            '12': 'Sparse Text with OSD'
        }
        
        self.psm_times = {psm: 0 for psm in self.psm_modes.keys()}
        self.psm_counts = {psm: 0 for psm in self.psm_modes.keys()}
        self.failed_images = {}
        self.completed_images = set()
        
    def preprocess_image(self, image):
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        
        return enhanced
    
    def extract_complete_ocr(self, image_path, output_base_dir, attempt=1, max_attempts=3, timeout_per_psm=60):
        if attempt > max_attempts:
            print(f"Max attempts reached for {Path(image_path).name}")
            self.failed_images[image_path] = f"Failed after {max_attempts} attempts"
            return None
        
        image_name = Path(image_path).stem
        if image_path in self.completed_images:
            print(f"Skipping already processed: {image_name}")
            return None
            
        print(f"Attempt {attempt}/{max_attempts} for {image_name}")
        
        if not os.path.exists(image_path):
            print(f"Image not found: {image_path}")
            return None
        
        if 'front' in image_path.lower():
            doc_type = 'front'
        elif 'back' in image_path.lower():
            doc_type = 'back'
        else:
            doc_type = 'other'
        
        image_output_dir = Path(output_base_dir) / doc_type / image_name
        image_output_dir.mkdir(parents=True, exist_ok=True)
        
        if self.is_processing_complete(image_output_dir):
            print(f"Already completed: {image_name}")
            self.completed_images.add(image_path)
            return self.load_existing_results(image_output_dir)
        
        image = cv2.imread(image_path)
        if image is None:
            print(f"Failed to read image: {image_path}")
            return None
        
        processed_image = self.preprocess_image(image)
        
        all_results = {}
        incomplete_psms = []
        
        for psm, description in self.psm_modes.items():
            print(f"PSM {psm}...")
            
            start_time = time.time()
            
            try:
                with time_limit(timeout_per_psm):
                    ocr_data = pytesseract.image_to_data(
                        processed_image, 
                        config=f'--psm {psm} -c preserve_interword_spaces=1',
                        output_type=pytesseract.Output.DICT,
                        lang='fra+eng'
                    )
                    
                    text_elements = []
                    n_boxes = len(ocr_data['level'])
                    
                    for i in range(n_boxes):
                        confidence = float(ocr_data['conf'][i])
                        text = ocr_data['text'][i].strip()
                        
                        if text:
                            x, y, w, h = ocr_data['left'][i], ocr_data['top'][i], ocr_data['width'][i], ocr_data['height'][i]
                            
                            text_elements.append({
                                'text': text,
                                'confidence': confidence,
                                'bbox': (x, y, w, h),
                                'line_num': ocr_data['line_num'][i],
                                'block_num': ocr_data['block_num'][i],
                                'word_num': ocr_data['word_num'][i]
                            })
                    
                    full_text = pytesseract.image_to_string(
                        processed_image, 
                        config=f'--psm {psm}',
                        lang='fra+eng'
                    ).strip()
                    
                    psm_time = time.time() - start_time
                    self.psm_times[psm] += psm_time
                    self.psm_counts[psm] += 1
                    
                    psm_result = {
                        'psm_mode': psm,
                        'description': description,
                        'total_elements': len(text_elements),
                        'average_confidence': np.mean([elem['confidence'] for elem in text_elements]) if text_elements else 0,
                        'full_text': full_text,
                        'text_elements': text_elements,
                        'processing_time_seconds': round(psm_time, 2),
                        'language': 'fra+eng',
                        'success': True,
                        'image_filename': Path(image_path).name,
                        'image_path': str(image_path),
                        'document_type': doc_type,
                        'timestamp': np.datetime64('now').astype(str)
                    }
                    
                    all_results[psm] = psm_result
                    
                    self.save_psm_result(image_output_dir, psm, psm_result)
                    
                    print(f"PSM {psm}: {len(text_elements)} elements, {psm_time:.1f}s")
                    
            except TimeoutException:
                print(f"Timeout PSM {psm}")
                incomplete_psms.append(psm)
            except Exception as e:
                print(f"PSM {psm} Error: {e}")
                incomplete_psms.append(psm)
        
        successful_psms = [psm for psm in self.psm_modes if psm not in incomplete_psms]
        
        if not successful_psms:
            print(f"All PSM modes failed for {image_name}, retrying...")
            time.sleep(2)
            return self.extract_complete_ocr(image_path, output_base_dir, attempt + 1, max_attempts, timeout_per_psm)
        
        self.completed_images.add(image_path)
        
        print(f"Saved PSM results to: {image_output_dir}")
        print(f"Success: {len(successful_psms)}/{len(self.psm_modes)} PSM modes")
        
        return all_results
    
    def is_processing_complete(self, image_output_dir):
        required_files = [f'psm_{psm}.json' for psm in self.psm_modes]
        return all((image_output_dir / file).exists() for file in required_files)
    
    def load_existing_results(self, image_output_dir):
        results = {}
        for psm in self.psm_modes:
            psm_path = image_output_dir / f'psm_{psm}.json'
            if psm_path.exists():
                with open(psm_path, 'r', encoding='utf-8') as f:
                    results[psm] = json.load(f)
        return results if results else None
    
    def save_psm_result(self, output_dir, psm_mode, psm_result):
        psm_filename = f"psm_{psm_mode}.json"
        psm_path = output_dir / psm_filename
        
        with open(psm_path, 'w', encoding='utf-8') as f:
            json.dump(psm_result, f, indent=2, ensure_ascii=False)
    
    def find_best_psm(self, results):
        if not results:
            return None
            
        best_psm = None
        best_score = 0
        
        for psm, result in results.items():
            element_count = result.get('total_elements', 0)
            avg_confidence = result.get('average_confidence', 0)
            
            score = (element_count * 0.6) + (avg_confidence * 0.4)
            
            if score > best_score:
                best_score = score
                best_psm = psm
        
        return best_psm
    
    def process_batch(self, image_paths, output_base_dir="data/ocr_extraction", batch_size=5, 
                     max_attempts=3, timeout_per_psm=60, delay_between_batches=2):
        
        print(f"Starting batch processing: {len(image_paths)} images")
        print(f"Batch size: {batch_size}, Max attempts: {max_attempts}, Timeout: {timeout_per_psm}s")
        
        total_batches = (len(image_paths) + batch_size - 1) // batch_size
        all_results = {}
        
        for batch_idx in range(0, len(image_paths), batch_size):
            batch = image_paths[batch_idx:batch_idx + batch_size]
            batch_num = (batch_idx // batch_size) + 1
            
            print(f"Processing Batch {batch_num}/{total_batches} ({len(batch)} images)")
            
            batch_results = {}
            batch_failures = []
            
            for image_path in tqdm(batch, desc=f"Batch {batch_num}"):
                try:
                    result = self.extract_complete_ocr(
                        image_path, 
                        output_base_dir, 
                        attempt=1, 
                        max_attempts=max_attempts, 
                        timeout_per_psm=timeout_per_psm
                    )
                    if result:
                        batch_results[image_path] = result
                    else:
                        batch_failures.append(image_path)
                except Exception as e:
                    print(f"Error processing {Path(image_path).name}: {e}")
                    batch_failures.append(image_path)
            
            all_results.update(batch_results)
            
            successful = len(batch_results)
            failed = len(batch_failures)
            print(f"Batch {batch_num} Summary: {successful} successful, {failed} failed")
            
            if batch_failures:
                print(f"Failed in this batch: {[Path(f).name for f in batch_failures]}")
            
            if batch_idx + batch_size < len(image_paths) and delay_between_batches > 0:
                print(f"Waiting {delay_between_batches}s before next batch...")
                time.sleep(delay_between_batches)
        
        return all_results
    
    def process_directory(self, input_dir, output_base_dir="data/ocr_extraction", 
                         batch_size=5, max_attempts=3, timeout_per_psm=60):
        input_path = Path(input_dir)
        
        if not input_path.exists():
            print(f"Input directory not found: {input_dir}")
            return
        
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
        image_files = [str(f) for f in input_path.rglob('*') 
                      if f.suffix.lower() in image_extensions and f.is_file()]
        
        print(f"Found {len(image_files)} images in {input_dir}")
        
        if not image_files:
            print("No images found to process")
            return
        
        total_start_time = time.time()
        
        results = self.process_batch(
            image_files, 
            output_base_dir, 
            batch_size, 
            max_attempts, 
            timeout_per_psm
        )
        
        total_time = time.time() - total_start_time
        
        print(f"PROCESSING COMPLETE!")
        print(f"Final Results:")
        print(f"Successful: {len(results)}/{len(image_files)}")
        print(f"Failed: {len(self.failed_images)}/{len(image_files)}")
        print(f"Total Time: {total_time:.1f}s")
        print(f"Output: {output_base_dir}")
        
        if self.failed_images:
            print(f"Failed images:")
            for img, reason in list(self.failed_images.items())[:10]:
                print(f"{Path(img).name}: {reason}")
            if len(self.failed_images) > 10:
                print(f"... and {len(self.failed_images) - 10} more")
        
        return results

def main():
    extractor = BatchOCRExtractor()
    
    print("BATCH OCR EXTRACTOR (PSM 3, 11, 12)")
    
    print("Options:")
    print("1. Process single image")
    print("2. Process front documents")
    print("3. Process back documents")
    print("4. Process custom directory")
    print("5. Configure batch settings")
    
    choice = input("Enter choice (1-5): ").strip()
    
    if choice == "1":
        image_path = input("Enter image path: ").strip()
        if os.path.exists(image_path):
            result = extractor.extract_complete_ocr(image_path, "data/ocr_extraction")
            if result:
                total_elements = sum(len(r['text_elements']) for r in result.values())
                print(f"Extraction complete! Total elements: {total_elements}")
        else:
            print("Image not found")
    
    elif choice in ["2", "3", "4"]:
        if choice == "2":
            input_dir = "data/preprocessed/front"
        elif choice == "3":
            input_dir = "data/preprocessed/back"
        else:
            input_dir = input("Enter directory path: ").strip()
        
        if os.path.exists(input_dir):
            batch_size = int(input("Batch size (default 5): ") or "5")
            timeout = int(input("Timeout per PSM in seconds (default 60): ") or "60")
            
            print(f"Processing {input_dir}...")
            extractor.process_directory(
                input_dir, 
                "data/ocr_extraction",
                batch_size=batch_size,
                timeout_per_psm=timeout
            )
        else:
            print(f"Directory not found: {input_dir}")
    
    elif choice == "5":
        print("Configure default settings:")
        batch_size = int(input("Default batch size (5): ") or "5")
        timeout = int(input("Default timeout per PSM (60): ") or "60")
        max_attempts = int(input("Max attempts per image (3): ") or "3")
        print("Settings configured")
    
    else:
        print("Invalid choice")
