#!/usr/bin/env python3

import cv2
import numpy as np
import pytesseract
from pathlib import Path
import pandas as pd
from tqdm import tqdm
import argparse
import os

class ImprovedDocumentPreprocessor:
    def __init__(self):
        self.denoise_strength = 7
        self.clahe_clip_limit = 2.0
        self.min_contour_area = 3000
        self.max_contour_area_ratio = 0.95
        self.contour_solidity_thresh = 0.7
        
    def convert_to_grayscale(self, image):
        if len(image.shape) == 3:
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return image
    
    def apply_denoising(self, image):
        return cv2.fastNlMeansDenoising(
            image, 
            None,
            h=self.denoise_strength,
            templateWindowSize=7,
            searchWindowSize=21
        )
    
    def enhance_contrast(self, image):
        clahe = cv2.createCLAHE(
            clipLimit=self.clahe_clip_limit,
            tileGridSize=(8, 8)
        )
        return clahe.apply(image)
    
    def apply_thresholding(self, image):
        return cv2.adaptiveThreshold(
            image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 11, 2
        )
    
    def detect_orientation(self, image):
        angles = []
        
        try:
            if len(image.shape) == 3:
                rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            else:
                rgb_image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
            
            osd = pytesseract.image_to_osd(rgb_image)
            for line in osd.split('\n'):
                if 'Rotate' in line:
                    rotation = int(line.split(':')[1].strip())
                    angles.append(rotation)
                    break
        except:
            pass
        
        skew_angle = self.detect_skew_angle(image)
        if abs(skew_angle) > 1.0:
            angles.append(skew_angle)
        
        text_angle = self.detect_text_orientation(image)
        if abs(text_angle) > 1.0:
            angles.append(text_angle)
        
        if not angles:
            return 0
        
        return self.most_common_angle(angles)
    
    def detect_skew_angle(self, image):
        edges = cv2.Canny(image, 30, 100, apertureSize=3)
        
        lines = cv2.HoughLines(edges, 1, np.pi/180, threshold=80)
        
        if lines is None:
            return 0
        
        angles = []
        for rho, theta in lines[:, 0]:
            angle = np.degrees(theta) - 90
            if -60 <= angle <= 60:
                angles.append(angle)
        
        if not angles:
            return 0
        
        return np.median(angles)
    
    def detect_text_orientation(self, image):
        try:
            osd = pytesseract.image_to_osd(image)
            for line in osd.split('\n'):
                if 'Rotate' in line:
                    return int(line.split(':')[1].strip())
        except:
            pass
        return 0
    
    def most_common_angle(self, angles):
        rounded_angles = [round(angle / 90) * 90 for angle in angles]
        
        angle_counts = {}
        for angle in rounded_angles:
            angle_counts[angle] = angle_counts.get(angle, 0) + 1
        
        return max(angle_counts.items(), key=lambda x: x[1])[0]
    
    def correct_orientation(self, image):
        angle = self.detect_orientation(image)
        
        if angle == 0:
            return image, 0
        
        if angle in [90, 180, 270]:
            if angle == 90:
                corrected = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
            elif angle == 180:
                corrected = cv2.rotate(image, cv2.ROTATE_180)
            elif angle == 270:
                corrected = cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
            return corrected, angle
        
        return image, 0
    
    def find_document_contour_improved(self, image):
        contour1 = self._find_contour_standard(image)
        if contour1 is not None:
            return contour1
        
        contour2 = self._find_contour_aggressive(image)
        if contour2 is not None:
            return contour2
        
        return None
    
    def _find_contour_standard(self, image):
        blurred = cv2.GaussianBlur(image, (3, 3), 0)
        
        binary = cv2.adaptiveThreshold(
            blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 15, 5
        )
        
        kernel = np.ones((2, 2), np.uint8)
        cleaned = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel)
        
        return self._filter_contours(cleaned, image)
    
    def _find_contour_aggressive(self, image):
        blurred = cv2.GaussianBlur(image, (5, 5), 0)
        
        _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        kernel = np.ones((3, 3), np.uint8)
        cleaned = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel, iterations=2)
        
        return self._filter_contours(cleaned, image)
    
    def _filter_contours(self, binary_image, original_image):
        contours, _ = cv2.findContours(binary_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return None
        
        h, w = original_image.shape
        image_area = w * h
        valid_contours = []
        
        for contour in contours:
            area = cv2.contourArea(contour)
            
            if area < self.min_contour_area or area > image_area * self.max_contour_area_ratio:
                continue
            
            x, y, cw, ch = cv2.boundingRect(contour)
            aspect_ratio = cw / ch if ch > 0 else 0
            
            if not (0.3 <= aspect_ratio <= 3.0):
                continue
            
            hull = cv2.convexHull(contour)
            hull_area = cv2.contourArea(hull)
            
            if hull_area > 0:
                solidity = area / hull_area
                if solidity >= self.contour_solidity_thresh:
                    perimeter = cv2.arcLength(contour, True)
                    if perimeter > 0:
                        circularity = 4 * np.pi * area / (perimeter * perimeter)
                        if circularity > 0.1:
                            valid_contours.append((contour, area))
        
        if not valid_contours:
            return None
        
        ideal_area = image_area * 0.4
        best_contour = min(valid_contours, key=lambda x: abs(x[1] - ideal_area))[0]
        
        return best_contour
    
    def smart_crop_decision(self, image, contour):
        if contour is None:
            return image, False
        
        x, y, w, h = cv2.boundingRect(contour)
        image_h, image_w = image.shape
        
        contour_coverage = (w * h) / (image_w * image_h)
        
        if contour_coverage > 0.8:
            pad_x = int(w * 0.005)
            pad_y = int(h * 0.005)
            should_crop = contour_coverage < 0.98
            
        elif contour_coverage > 0.5:
            pad_x = int(w * 0.01)
            pad_y = int(h * 0.01)
            should_crop = True
            
        elif contour_coverage > 0.2:
            pad_x = int(w * 0.02)
            pad_y = int(h * 0.02)
            should_crop = True
            
        else:
            return image, False
        
        if not should_crop:
            return image, False
        
        x = max(0, x - pad_x)
        y = max(0, y - pad_y)
        w = min(image_w - x, w + 2 * pad_x)
        h = min(image_h - y, h + 2 * pad_y)
        
        cropped = image[y:y+h, x:x+w]
        
        original_area = image_w * image_h
        cropped_area = cropped.shape[0] * cropped.shape[1]
        
        if cropped_area < original_area * 0.98:
            return cropped, True
        
        return image, False
    
    def extract_document_region(self, image):
        contour = self.find_document_contour_improved(image)
        
        if contour is None:
            print("No suitable contour found")
            return image, False
        
        return self.smart_crop_decision(image, contour)
    
    def full_preprocessing_pipeline(self, image, save_output_path=None):
        """Enhanced preprocessing pipeline that can work with GUI sessions"""
        print("Applying enhanced preprocessing pipeline...")
        
        gray = self.convert_to_grayscale(image)
        print("Grayscale conversion")
        
        denoised = self.apply_denoising(gray)
        print("Denoising")
        
        enhanced = self.enhance_contrast(denoised)
        print("Contrast enhancement")
        
        oriented, orientation_angle = self.correct_orientation(enhanced)
        if orientation_angle != 0:
            print(f"Orientation corrected: {orientation_angle}°")
        else:
            print("Orientation correct")
        
        extracted, was_cropped = self.extract_document_region(oriented)
        if was_cropped:
            original_area = oriented.shape[0] * oriented.shape[1]
            cropped_area = extracted.shape[0] * extracted.shape[1]
            reduction = (1 - cropped_area/original_area) * 100
            print(f"Document region extracted ({reduction:.1f}% reduction)")
        else:
            print("Using full image")
        
        final = self.apply_thresholding(extracted)
        print("Adaptive thresholding")
        
        # Save output if path provided (for GUI integration)
        if save_output_path:
            output_dir = Path(save_output_path).parent
            output_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(save_output_path), final, [cv2.IMWRITE_PNG_COMPRESSION, 3])
            print(f"Saved processed image to: {save_output_path}")
        
        return final, was_cropped, orientation_angle

# Batch processing functions (for standalone script usage)
def get_image_paths(input_base_dir=None):
    """Get image paths - supports both hardcoded and custom directories"""
    if input_base_dir is None:
        processed_dir = Path("data/processed")  # Default hardcoded path
    else:
        processed_dir = Path(input_base_dir)
        
    front_dir = processed_dir / "front"
    back_dir = processed_dir / "back"
    
    image_extensions = {'.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.tif'}
    
    front_images = []
    back_images = []
    
    if front_dir.exists():
        front_images = [f for f in front_dir.iterdir() 
                       if f.suffix.lower() in image_extensions and f.is_file()]
    
    if back_dir.exists():
        back_images = [f for f in back_dir.iterdir() 
                      if f.suffix.lower() in image_extensions and f.is_file()]
    
    print(f"Found {len(front_images)} front images, {len(back_images)} back images")
    return front_images, back_images

def validate_file_path(file_path):
    path = Path(file_path)
    if not path.exists():
        print(f"File not found: {path}")
        return None
    
    img = cv2.imread(str(path))
    if img is None:
        print(f"Cannot read image: {path}")
        return None
    
    print(f"Found: {path.name} ({img.shape[1]}x{img.shape[0]})")
    return str(path)

def process_single_image(input_path, output_path=None, image_type="document"):
    """Process single image - compatible with GUI session system"""
    try:
        valid_path = validate_file_path(input_path)
        if not valid_path:
            return {"status": "file_not_found", "filename": input_path.name}
        
        image = cv2.imread(valid_path)
        
        preprocessor = ImprovedDocumentPreprocessor()
        
        print(f"{image_type}: {input_path.name}")
        
        # Use output_path if provided, otherwise don't save
        processed, was_cropped, orientation_angle = preprocessor.full_preprocessing_pipeline(
            image, 
            save_output_path=output_path
        )
        
        # If output_path wasn't used in pipeline but was provided, save now
        if output_path and not os.path.exists(output_path):
            output_dir = Path(output_path).parent
            output_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(output_path), processed, [cv2.IMWRITE_PNG_COMPRESSION, 3])
        
        print(f"Successfully processed {input_path.name}")
        
        return {
            "status": "success",
            "filename": input_path.name,
            "image_type": image_type,
            "processed_path": str(output_path) if output_path else None,
            "original_path": str(input_path),
            "was_cropped": was_cropped,
            "orientation_angle": orientation_angle,
            "processed_image": processed  # Return the image array for GUI use
        }
        
    except Exception as e:
        print(f"Error processing {input_path.name}: {str(e)}")
        return {"status": f"error: {str(e)}", "filename": input_path.name, "image_type": image_type}

def process_uploaded_image(input_path, session_dir, filename=None):
    """GUI-compatible function to process uploaded images"""
    if filename is None:
        filename = Path(input_path).name
        
    preprocessed_dir = Path(session_dir) / "preprocessed"
    preprocessed_dir.mkdir(parents=True, exist_ok=True)
    
    output_path = preprocessed_dir / f"processed_{filename}"
    
    result = process_single_image(
        input_path=input_path,
        output_path=output_path,
        image_type="uploaded"
    )
    
    return result

def main():
    parser = argparse.ArgumentParser(description="Improved Document Preprocessing Pipeline")
    parser.add_argument("--output-manifest", required=True, help="Output manifest CSV")
    parser.add_argument("--input-dir", help="Custom input directory (optional)")
    parser.add_argument("--output-dir", help="Custom output directory (optional)")
    
    args = parser.parse_args()
    
    # Use custom directories if provided, otherwise default
    input_base_dir = args.input_dir if args.input_dir else None
    output_base_dir = args.output_dir if args.output_dir else "data/preprocessed"
    
    preprocessed_dir = Path(output_base_dir)
    front_output_dir = preprocessed_dir / "front"
    back_output_dir = preprocessed_dir / "back"
    
    front_output_dir.mkdir(parents=True, exist_ok=True)
    back_output_dir.mkdir(parents=True, exist_ok=True)
    
    front_images, back_images = get_image_paths(input_base_dir)
    total_images = len(front_images) + len(back_images)
    
    print(f"Document Preprocessing Pipeline")
    print(f"Processing {total_images} total images")
    if input_base_dir:
        print(f"Input: {input_base_dir}")
    else:
        print(f"Input: data/processed/front,back/")
    print(f"Output: {output_base_dir}/front,back/")
    
    results = []
    successful = 0
    total_cropped = 0
    total_oriented = 0
    
    print(f"Processing {len(front_images)} front images...")
    for front_path in tqdm(front_images, desc="Front images"):
        output_path = front_output_dir / f"processed_{front_path.name}"
        result = process_single_image(front_path, output_path, "front")
        
        results.append(result)
        if result['status'] == 'success':
            successful += 1
            if result.get('was_cropped', False):
                total_cropped += 1
            if result.get('orientation_angle', 0) != 0:
                total_oriented += 1
    
    print(f"Processing {len(back_images)} back images...")
    for back_path in tqdm(back_images, desc="Back images"):
        output_path = back_output_dir / f"processed_{back_path.name}"
        result = process_single_image(back_path, output_path, "back")
        
        results.append(result)
        if result['status'] == 'success':
            successful += 1
            if result.get('was_cropped', False):
                total_cropped += 1
            if result.get('orientation_angle', 0) != 0:
                total_oriented += 1
    
    results_df = pd.DataFrame(results)
    results_df.to_csv(args.output_manifest, index=False)
    
    print(f"PREPROCESSING COMPLETE")
    print(f"Total images processed: {total_images}")
    print(f"Successful: {successful}")
    print(f"Failed: {total_images - successful}")
    print(f"Document regions extracted: {total_cropped} images")
    print(f"Images reoriented: {total_oriented} images")
    
    print(f"Output structure:")
    print(f"Front images: {front_output_dir}")
    print(f"Back images: {back_output_dir}")
    print(f"Results manifest: {args.output_manifest}")

