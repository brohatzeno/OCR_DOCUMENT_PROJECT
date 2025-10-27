import argparse
import sys
import os
from pathlib import Path
import json
from datetime import datetime
import cv2
import numpy as np
import pytesseract
import joblib
import re

# Add the current directory to Python path
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)

try:
    from image_tuning import ImprovedDocumentPreprocessor
    from ml_model import TokenAwareFieldExtractionSystem  # Fixed import name
except ImportError as e:
    print(f"Import Error: {e}")
    print(f"Current directory: {current_dir}")
    print(f"Files in directory: {os.listdir(current_dir)}")
    sys.exit(1)

class DocumentExtractionPipeline:
    def __init__(self, model_dir="./ner_field_model_token_aware"):  # Updated path
        self.model_dir = Path(model_dir)
        self.preprocessor = ImprovedDocumentPreprocessor()
        self.ner_system = TokenAwareFieldExtractionSystem(model_dir=model_dir)  # Fixed class name
        self.model_loaded = False
        
        self.load_ner_model()
        
        # Add debug information
        self.debug_model_state()
    
    def debug_model_state(self):
        """Debug the model state to identify issues"""
        print("\n🔍 NER MODEL DEBUG INFORMATION")
        print("=" * 50)
        
        # Check model directory
        print(f"1. Model directory: {self.model_dir}")
        print(f"   Exists: {self.model_dir.exists()}")
        
        # Check for model files
        model_files = list(self.model_dir.glob("*.pth"))
        print(f"2. Model files found: {len(model_files)}")
        for model_file in model_files:
            print(f"   - {model_file.name}")
        
        # Check model components
        print(f"3. Model loaded: {self.model_loaded}")
        if self.model_loaded:
            print(f"   Model type: {type(self.ner_system.model)}")
            print(f"   Device: {self.ner_system.device}")
    
    def load_ner_model(self):
        """Load your trained NER model"""
        try:
            # First try to load existing model
            self.ner_system.load_model()
            self.model_loaded = True
            print("✅ NER Field Extraction Model loaded successfully!")
            return True
            
        except Exception as e:
            print(f"❌ Error loading NER model: {e}")
            print("⚠️  Please train the model first by running: python ml_model.py")
            return False
    
    def create_session_directory(self, base_dir="data/temp"):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        session_id = f"session_{timestamp}"
        session_dir = Path(base_dir) / session_id
        session_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"Created session directory: {session_dir}")
        return session_dir, session_id
    
    def preprocess_image(self, image_path, output_dir):
        print(f"Step 1: Preprocessing")
        print(f"Input: {image_path}")
        
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Failed to read image: {image_path}")
        
        print(f"Original size: {image.shape[1]}x{image.shape[0]}")
        
        preprocessed, was_cropped, orientation_angle = self.preprocessor.full_preprocessing_pipeline(image)
        
        metadata = {
            'original_path': str(image_path),
            'original_size': {'width': image.shape[1], 'height': image.shape[0]},
            'preprocessed_size': {'width': preprocessed.shape[1], 'height': preprocessed.shape[0]},
            'was_cropped': was_cropped,
            'orientation_corrected': orientation_angle,
            'timestamp': datetime.now().isoformat()
        }
        
        print(f"Preprocessing complete:")
        print(f"   Cropped: {was_cropped}")
        print(f"   Orientation corrected: {orientation_angle}°")
        
        return preprocessed, metadata
    
    def extract_text_with_ocr(self, image, output_dir):
        print(f"Step 2: OCR Extraction")
        
        print(f"Running Tesseract OCR with multiple PSM modes...")
        
        all_elements = []
        psm_results = {}
        
        psm_modes = {
            '3': 'Fully Automatic Page Segmentation',
            '11': 'Sparse Text', 
            '12': 'Sparse Text with OSD'
        }
        
        for psm, description in psm_modes.items():
            print(f"  Running PSM {psm} ({description})...")
            
            try:
                config = f'--psm {psm} -c preserve_interword_spaces=1'
                
                ocr_data = pytesseract.image_to_data(
                    image,
                    config=config,
                    output_type=pytesseract.Output.DICT,
                    lang='fra+eng'
                )
                
                elements = []
                n_boxes = len(ocr_data['level'])
                
                for i in range(n_boxes):
                    text = ocr_data['text'][i].strip()
                    if text:
                        elements.append({
                            'text': text,
                            'confidence': float(ocr_data['conf'][i]),
                            'bbox': {
                                'x': ocr_data['left'][i],
                                'y': ocr_data['top'][i],
                                'width': ocr_data['width'][i],
                                'height': ocr_data['height'][i]
                            },
                            'line_num': ocr_data['line_num'][i],
                            'block_num': ocr_data['block_num'][i],
                            'word_num': ocr_data.get('word_num', [0]*n_boxes)[i],
                            'psm_mode': psm
                        })
                
                full_text = pytesseract.image_to_string(image, config=config, lang='fra+eng').strip()
                
                psm_result = {
                    'elements': elements,
                    'full_text': full_text,
                    'total_elements': len(elements),
                    'average_confidence': np.mean([e['confidence'] for e in elements]) if elements else 0,
                    'description': description,
                    'timestamp': datetime.now().isoformat()
                }
                
                psm_results[psm] = psm_result
                
                print(f"    PSM {psm}: {len(elements)} elements, avg confidence: {psm_result['average_confidence']:.2f}%")
                
                # Save individual PSM JSON
                psm_output_path = Path(output_dir) / f"psm_{psm}.json"
                with open(psm_output_path, 'w', encoding='utf-8') as f:
                    json.dump(psm_result, f, indent=2, ensure_ascii=False)
                
                # Add elements to combined list
                all_elements.extend(elements)
                
            except Exception as e:
                print(f"    ERROR in PSM {psm}: {e}")
                continue
        
        # Remove duplicates (same text, same position)
        unique_elements = []
        seen_elements = set()
        
        for element in all_elements:
            element_key = (element['text'], element['bbox']['x'], element['bbox']['y'])
            if element_key not in seen_elements:
                seen_elements.add(element_key)
                unique_elements.append(element)
        
        print(f"Combined unique elements: {len(unique_elements)} (from {len(all_elements)} total)")
        
        ocr_output = {
            'elements': unique_elements,
            'psm_results': psm_results,
            'total_elements': len(unique_elements),
            'average_confidence': np.mean([e['confidence'] for e in unique_elements]) if unique_elements else 0,
            'timestamp': datetime.now().isoformat()
        }
        
        output_path = Path(output_dir) / "ocr_results.json"
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(ocr_output, f, indent=2, ensure_ascii=False)
        
        print(f"OCR extraction complete:")
        print(f"   Text elements extracted: {len(unique_elements)}")
        print(f"   Average confidence: {ocr_output['average_confidence']:.2f}%")
        print(f"   PSM modes used: {list(psm_modes.keys())}")
        
        return unique_elements
    
    def extract_fields_with_ner(self, ocr_elements, output_dir):
        """Extract fields using your NER model"""
        print(f"Step 3: NER Field Extraction")
        
        if not self.model_loaded:
            raise RuntimeError("NER model not loaded. Please train the model first.")
        
        print(f"Using NER model for field extraction...")
        print(f"Processing {len(ocr_elements)} OCR elements")
        
        try:
            # Use your NER system to extract fields
            extracted_fields = self.ner_system.extract_fields(ocr_elements)
            
            print(f"NER extraction complete:")
            for field, value in extracted_fields.items():
                print(f"   {field}: {value}")
            
            # Save NER results
            ner_output = {
                'extracted_fields': extracted_fields,
                'ocr_elements_count': len(ocr_elements),
                'timestamp': datetime.now().isoformat()
            }
            
            output_path = Path(output_dir) / "ner_results.json"
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(ner_output, f, indent=2, ensure_ascii=False)
            
            return extracted_fields
            
        except Exception as e:
            print(f"❌ NER extraction failed: {e}")
            # Fallback to rule-based extraction
            return self.rule_based_fallback(ocr_elements, output_dir)
    
    def rule_based_fallback(self, elements, output_dir):
        """Rule-based field extraction as fallback"""
        print("Using rule-based field extraction fallback...")
        
        predictions = []
        
        for element in elements:
            text = element['text'].upper().strip()
            
            # Simple rule-based classification
            if any(word in text for word in ['NOM', 'SURNAME', 'LAST', 'NAME']):
                label = 'SURNAME'
            elif any(word in text for word in ['PRÉNOM', 'GIVEN', 'FIRST', 'PRENOM']):
                label = 'GIVEN_NAMES'
            elif any(word in text for word in ['DATE', 'BIRTH', 'NAISSANCE', 'DOB']):
                label = 'BIRTH_DATE'
            elif any(word in text for word in ['SEXE', 'SEX', 'GENDER']):
                label = 'SEX'
            elif any(word in text for word in ['NATIONALITÉ', 'NATIONALITY', 'NATION', 'PAYS']):
                label = 'NATIONALITY'
            elif re.search(r'\d{1,2}\.\d{1,2}\.\d{4}', text):
                label = 'BIRTH_DATE'
            elif text in ['M', 'F', 'H', 'HOMME', 'FEMME']:
                label = 'SEX'
            elif len(text) == 3 and text.isalpha() and text.isupper():
                label = 'NATIONALITY'
            else:
                label = 'OTHER'
            
            predictions.append({
                'text': element['text'],
                'label': label,
                'confidence': element.get('confidence', 50.0),
                'bbox': element['bbox']
            })
        
        # Convert to extracted fields format
        extracted_fields = self.predictions_to_fields(predictions)
        
        print(f"Rule-based extraction complete:")
        for field, value in extracted_fields.items():
            print(f"   {field}: {value}")
        
        return extracted_fields
    
    def predictions_to_fields(self, predictions):
        """Convert predictions list to extracted fields dictionary"""
        fields = {
            'SURNAME': [],
            'GIVEN_NAMES': [],
            'BIRTH_DATE': [],
            'SEX': [],
            'NATIONALITY': []
        }
        
        for pred in predictions:
            label = pred['label']
            if label in fields:
                fields[label].append({
                    'text': pred['text'],
                    'confidence': pred['confidence']
                })
        
        extracted_fields = {}
        
        for field, detections in fields.items():
            if detections:
                detections.sort(key=lambda x: x['confidence'], reverse=True)
                
                if field in ['SURNAME', 'GIVEN_NAMES']:
                    top_detections = [d for d in detections[:3] if d['confidence'] > 30]
                    extracted_fields[field] = ' '.join([d['text'] for d in top_detections])
                else:
                    best = detections[0]
                    extracted_fields[field] = best['text']
            else:
                extracted_fields[field] = 'Not detected'
        
        return extracted_fields
    
    def process_uploaded_image(self, image_path, output_base_dir="data/temp"):
        """Main method to process uploaded images via GUI"""
        print(f"🔄 Processing uploaded image: {image_path}")
        
        session_dir, session_id = self.create_session_directory(output_base_dir)
        
        try:
            # 1. Preprocess image
            preprocessed_image, preprocess_meta = self.preprocess_image(image_path, session_dir)
            
            # 2. Extract OCR
            ocr_elements = self.extract_text_with_ocr(preprocessed_image, session_dir)
            
            if not ocr_elements:
                return {
                    'status': 'error', 
                    'error': 'No text elements found in image',
                    'session_dir': str(session_dir)
                }
            
            # 3. Extract fields using NER
            extracted_fields = self.extract_fields_with_ner(ocr_elements, session_dir)
            
            # 4. Prepare results
            results = {
                'session_id': session_id,
                'session_dir': str(session_dir),
                'image_path': str(image_path),
                'preprocessing': preprocess_meta,
                'extracted_fields': extracted_fields,
                'status': 'success',
                'timestamp': datetime.now().isoformat()
            }
            
            # Save session summary
            summary_path = session_dir / "session_summary.json"
            with open(summary_path, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
            
            print(f"✅ Pipeline Complete - Session ID: {session_id}")
            return results
            
        except Exception as e:
            print(f"❌ Pipeline Failed: {str(e)}")
            
            error_result = {
                'status': 'error',
                'error': str(e),
                'session_dir': str(session_dir),
                'timestamp': datetime.now().isoformat()
            }
            
            error_path = session_dir / "error.json"
            with open(error_path, 'w') as f:
                json.dump(error_result, f, indent=2)
            
            return error_result

# GUI Application
def launch_gui():
    try:
        import tkinter as tk
        from tkinter import ttk, filedialog, messagebox, scrolledtext
        import threading
        from PIL import Image, ImageTk
        
        class DocumentExtractionGUI:
            def __init__(self, root):
                self.root = root
                self.root.title("NER Document Field Extraction System")
                self.root.geometry("1000x700")
                
                self.pipeline = DocumentExtractionPipeline()
                self.current_image_path = None
                self.results = None
                self.session_dir = None
                
                self.setup_ui()
                
            def setup_ui(self):
                # Main frame
                main_frame = ttk.Frame(self.root, padding="10")
                main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
                
                # Configure grid weights
                self.root.columnconfigure(0, weight=1)
                self.root.rowconfigure(0, weight=1)
                main_frame.columnconfigure(1, weight=1)
                main_frame.rowconfigure(3, weight=1)
                
                # Title
                title_label = ttk.Label(main_frame, text="Document Field Extraction System", 
                                      font=("Arial", 16, "bold"))
                title_label.grid(row=0, column=0, columnspan=3, pady=(0, 20))
                
                # Upload section
                upload_frame = ttk.LabelFrame(main_frame, text="1. Upload Document", padding="10")
                upload_frame.grid(row=1, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=(0, 10))
                upload_frame.columnconfigure(1, weight=1)
                
                ttk.Button(upload_frame, text="Browse Image", 
                          command=self.browse_image).grid(row=0, column=0, padx=(0, 10))
                
                self.file_path_label = ttk.Label(upload_frame, text="No file selected")
                self.file_path_label.grid(row=0, column=1, sticky=(tk.W, tk.E))
                
                # Process button
                self.process_btn = ttk.Button(main_frame, text="Extract Fields", 
                                            command=self.start_processing, state="disabled")
                self.process_btn.grid(row=2, column=0, columnspan=3, pady=10)
                
                # Results section
                results_frame = ttk.LabelFrame(main_frame, text="Extraction Results", padding="10")
                results_frame.grid(row=3, column=0, columnspan=3, sticky=(tk.W, tk.E, tk.N, tk.S), pady=(10, 0))
                results_frame.columnconfigure(0, weight=1)
                results_frame.rowconfigure(0, weight=1)
                
                # Results text area
                self.results_text = scrolledtext.ScrolledText(results_frame, height=15, width=80)
                self.results_text.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
                
                # Progress bar
                self.progress = ttk.Progressbar(main_frame, mode='indeterminate')
                self.progress.grid(row=4, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=10)
                
                # Status label
                self.status_label = ttk.Label(main_frame, text="Ready")
                self.status_label.grid(row=5, column=0, columnspan=3)
                
            def browse_image(self):
                file_types = [
                    ("Image files", "*.jpg *.jpeg *.png *.bmp *.tiff *.tif"),
                    ("All files", "*.*")
                ]
                
                filename = filedialog.askopenfilename(title="Select document image", filetypes=file_types)
                if filename:
                    self.current_image_path = filename
                    self.file_path_label.config(text=filename)
                    self.process_btn.config(state="normal")
                    self.update_status("Image selected - ready to process")
                    
            def start_processing(self):
                if not self.current_image_path:
                    messagebox.showerror("Error", "Please select an image first")
                    return
                
                self.process_btn.config(state="disabled")
                self.progress.start()
                self.update_status("Processing image...")
                self.results_text.delete(1.0, tk.END)
                self.results_text.insert(tk.END, "Processing started...\n\n")
                
                # Run processing in separate thread
                thread = threading.Thread(target=self.run_processing)
                thread.daemon = True
                thread.start()
                
            def run_processing(self):
                """Updated processing method"""
                try:
                    self.results = self.pipeline.process_uploaded_image(self.current_image_path)
                    
                    if self.results['status'] == 'success':
                        self.root.after(0, self.display_results)
                    else:
                        self.root.after(0, lambda: self.processing_failed(self.results.get('error', 'Unknown error')))
                        
                except Exception as e:
                    error_msg = str(e)
                    self.root.after(0, lambda: self.processing_failed(error_msg))
            
            def display_results(self):
                self.progress.stop()
                self.process_btn.config(state="normal")
                self.update_status("Extraction completed successfully!")
                
                # Clear and display results
                self.results_text.delete(1.0, tk.END)
                
                if 'extracted_fields' in self.results:
                    fields = self.results['extracted_fields']
                    
                    self.results_text.insert(tk.END, "✅ EXTRACTED FIELDS:\n")
                    self.results_text.insert(tk.END, "=" * 50 + "\n\n")
                    
                    for field, value in fields.items():
                        self.results_text.insert(tk.END, f"• {field}: {value}\n")
                    
                    # Add session info
                    self.results_text.insert(tk.END, f"\n📁 Session ID: {self.results.get('session_id', 'N/A')}\n")
                    self.results_text.insert(tk.END, f"📊 OCR Elements: {len(self.results.get('preprocessing', {}).get('elements', []))}\n")
                    
                else:
                    self.results_text.insert(tk.END, "No fields extracted\n")
                
                messagebox.showinfo("Success", "Field extraction completed!")
            
            def processing_failed(self, error_msg):
                self.progress.stop()
                self.process_btn.config(state="normal")
                self.update_status(f"Error: {error_msg}")
                
                self.results_text.insert(tk.END, f"\n❌ PROCESSING FAILED:\n")
                self.results_text.insert(tk.END, f"Error: {error_msg}\n")
                
                messagebox.showerror("Processing Error", f"Failed to process image:\n{error_msg}")
            
            def update_status(self, message):
                self.status_label.config(text=message)
                
        root = tk.Tk()
        app = DocumentExtractionGUI(root)
        root.mainloop()
        
    except ImportError as e:
        print(f"GUI dependencies not available: {e}")
        print("Please install tkinter and PIL/Pillow for GUI functionality")
        return

def main():
    parser = argparse.ArgumentParser(description="NER Document Field Extraction Pipeline")
    parser.add_argument('--gui', action='store_true', help='Launch GUI application')
    
    args = parser.parse_args()
    
    if args.gui:
        print("Launching NER Document Extraction GUI...")
        launch_gui()
    else:
        print("NER Document Field Extraction System")
        print("Run with --gui to launch the graphical interface")
