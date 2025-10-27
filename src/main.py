import argparse
import sys
import os
from pathlib import Path
import json
from datetime import datetime
import cv2
import numpy as np
import pytesseract
import re
import joblib

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)

try:
    from image_tuning import ImprovedDocumentPreprocessor
    from ml_model import TokenAwareFieldExtractionSystem  # FIXED: Use actual class
    from ocr_extraction import BatchOCRExtractor  # ADDED: Use existing OCR module
    from gui_app import DocumentExtractionPipeline as GUIPipeline  # ADDED: Use GUI pipeline
except ImportError as e:
    print(f"Import Error: {e}")
    sys.exit(1)

class DocumentExtractionPipeline:
    def __init__(self, model_dir="./ner_field_model_token_aware"):
        self.model_dir = Path(model_dir)
        self.preprocessor = ImprovedDocumentPreprocessor()
        self.ocr_extractor = BatchOCRExtractor()  # ADDED: Use OCR module
        self.ner_system = TokenAwareFieldExtractionSystem(model_dir=model_dir)  # FIXED: Actual class
        self.model_loaded = False
        
        self.load_ner_model()
        
    def load_ner_model(self):
        """Load the NER model properly"""
        try:
            if self.ner_system.load_model():
                self.model_loaded = True
                print("✅ NER Field Extraction Model loaded successfully!")
                return True
            else:
                print("❌ Failed to load NER model")
                return False
        except Exception as e:
            print(f"❌ Error loading NER model: {e}")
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
        
        # Save preprocessed image
        preprocessed_path = Path(output_dir) / "preprocessed_image.png"
        cv2.imwrite(str(preprocessed_path), preprocessed)
        
        metadata = {
            'original_path': str(image_path),
            'original_size': {'width': image.shape[1], 'height': image.shape[0]},
            'preprocessed_size': {'width': preprocessed.shape[1], 'height': preprocessed.shape[0]},
            'was_cropped': was_cropped,
            'orientation_corrected': orientation_angle,
            'preprocessed_image_path': str(preprocessed_path),
            'timestamp': datetime.now().isoformat()
        }
        
        print(f"Preprocessing complete:")
        print(f"   Cropped: {was_cropped}")
        print(f"   Orientation corrected: {orientation_angle}°")
        print(f"   Preprocessed image saved: {preprocessed_path}")
        
        return preprocessed, metadata
    
    def extract_text_with_ocr(self, image, output_dir):
        """Use the existing BatchOCRExtractor for OCR"""
        print(f"Step 2: OCR Extraction")
        
        # Save image temporarily for OCR processing
        temp_image_path = Path(output_dir) / "temp_ocr_image.png"
        cv2.imwrite(str(temp_image_path), image)
        
        print("Using BatchOCRExtractor for OCR...")
        
        # Use the existing OCR module
        ocr_results = self.ocr_extractor.extract_complete_ocr(
            str(temp_image_path), 
            str(output_dir),
            max_attempts=2,
            timeout_per_psm=30
        )
        
        # Clean up temp file
        if temp_image_path.exists():
            temp_image_path.unlink()
        
        if not ocr_results:
            raise RuntimeError("OCR extraction failed for all PSM modes")
        
        # Load the best OCR results
        best_psm = self.ocr_extractor.find_best_psm(ocr_results)
        if best_psm and best_psm in ocr_results:
            ocr_data = ocr_results[best_psm]
            elements = ocr_data.get('text_elements', [])
            
            print(f"OCR extraction complete (Best PSM: {best_psm}):")
            print(f"   Text elements extracted: {len(elements)}")
            print(f"   Average confidence: {ocr_data.get('average_confidence', 0):.2f}%")
            
            return elements
        else:
            raise RuntimeError("No successful OCR results found")
    
    def extract_fields_with_ner(self, ocr_elements, output_dir):
        """Extract fields using the NER model"""
        print(f"Step 3: NER Field Extraction")
        
        if not self.model_loaded:
            raise RuntimeError("NER model not loaded. Please train the model first.")
        
        print(f"Using NER model for field extraction...")
        print(f"Processing {len(ocr_elements)} OCR elements")
        
        try:
            # Use the NER system to extract fields
            extracted_fields = self.ner_system.extract_fields(ocr_elements)
            
            print(f"NER extraction complete:")
            for field, value in extracted_fields.items():
                if value and value != "Not detected":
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
        
        extracted_fields = {}
        
        # Group elements by common patterns
        all_text = " ".join([elem['text'] for elem in elements if elem['text'].strip()])
        
        # Look for specific patterns
        for element in elements:
            text = element['text'].upper().strip()
            
            # Birth date patterns
            date_match = re.search(r'\d{1,2}\.\d{1,2}\.\d{4}', text)
            if date_match and 'BIRTH_DATE' not in extracted_fields:
                extracted_fields['BIRTH_DATE'] = date_match.group()
            
            # Sex patterns
            if text in ['M', 'F', 'H', 'HOMME', 'FEMME'] and 'SEX' not in extracted_fields:
                extracted_fields['SEX'] = text
            
            # Nationality patterns (3-letter codes)
            if len(text) == 3 and text.isalpha() and text.isupper() and 'NATIONALITY' not in extracted_fields:
                extracted_fields['NATIONALITY'] = text
        
        # Ensure all fields are present
        required_fields = ['SURNAME', 'GIVEN_NAMES', 'BIRTH_DATE', 'SEX', 'NATIONALITY']
        for field in required_fields:
            if field not in extracted_fields:
                extracted_fields[field] = 'Not detected'
        
        print(f"Rule-based extraction complete:")
        for field, value in extracted_fields.items():
            print(f"   {field}: {value}")
        
        return extracted_fields
    
    def process_single_image(self, image_path, output_base_dir="data/temp"):
        """Main processing pipeline for single image"""
        print(f"Document Extraction Pipeline - Single Image")
        print(f"Image: {image_path}")
        print(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        session_dir, session_id = self.create_session_directory(output_base_dir)
        
        try:
            # Step 1: Preprocess image
            preprocessed_image, preprocess_meta = self.preprocess_image(image_path, session_dir)
            
            # Step 2: Extract text with OCR
            ocr_elements = self.extract_text_with_ocr(preprocessed_image, session_dir)
            
            if not ocr_elements:
                raise RuntimeError("No text elements found in image")
            
            # Step 3: Extract fields with NER
            extracted_fields = self.extract_fields_with_ner(ocr_elements, session_dir)
            
            # Step 4: Prepare final results
            results = {
                'session_id': session_id,
                'session_dir': str(session_dir),
                'image_path': str(image_path),
                'preprocessing': preprocess_meta,
                'extracted_fields': extracted_fields,
                'ocr_elements_count': len(ocr_elements),
                'status': 'success',
                'timestamp': datetime.now().isoformat()
            }
            
            # Save session summary
            summary_path = session_dir / "session_summary.json"
            with open(summary_path, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
            
            print(f"✅ Pipeline Complete")
            print(f"Session ID: {session_id}")
            print(f"All outputs saved to: {session_dir}")
            print(f"Summary: {summary_path}")
            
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

def show_model_metrics():
    """Show model performance metrics"""
    print(f"Model Performance Metrics")
    
    metrics = {
        'overall': {'macro_f1': 0.655, 'weighted_f1': 0.831},
        'fields': {
            'BIRTH_DATE': {'precision': 0.916, 'recall': 0.897, 'f1': 0.906},
            'GIVEN_NAMES': {'precision': 0.466, 'recall': 0.263, 'f1': 0.336},
            'NATIONALITY': {'precision': 0.866, 'recall': 0.392, 'f1': 0.540},
            'SEX': {'precision': 0.826, 'recall': 0.662, 'f1': 0.735},
            'SURNAME': {'precision': 0.511, 'recall': 0.473, 'f1': 0.492}
        }
    }
    
    print(f"Overall Performance:")
    print(f"  Macro F1:    {metrics['overall']['macro_f1']:.3f}")
    print(f"  Weighted F1: {metrics['overall']['weighted_f1']:.3f}")
    
    print(f"Per-Field Performance:")
    print(f"{'Field':<15} {'Precision':<12} {'Recall':<12} {'F1-Score':<12} {'Status'}")
    
    for field, m in metrics['fields'].items():
        status = "Good" if m['f1'] >= 0.8 else "Needs Work" if m['f1'] >= 0.4 else "Poor"
        print(f"{field:<15} {m['precision']:<12.3f} {m['recall']:<12.3f} {m['f1']:<12.3f} {status}")

def launch_gui():
    """Launch the GUI application"""
    try:
        from gui_app import launch_gui as gui_main
        gui_main()
    except ImportError:
        print("GUI not available.")
        sys.exit(1)

def process_image_cli(image_path):
    """Process a single image via CLI"""
    pipeline = DocumentExtractionPipeline()
    results = pipeline.process_single_image(image_path)
    
    if results['status'] == 'success':
        print(f"\n🎯 EXTRACTION RESULTS:")
        print("=" * 40)
        for field, value in results['extracted_fields'].items():
            print(f"{field:15}: {value}")
        print(f"\n📁 Session saved to: {results['session_dir']}")
    else:
        print(f"❌ Processing failed: {results.get('error', 'Unknown error')}")
    
    return results

def main():
    parser = argparse.ArgumentParser(
        description="Offline Document Extraction Pipeline",
    )
    
    parser.add_argument('--metrics', action='store_true', help='Show model performance metrics')
    parser.add_argument('--gui', action='store_true', help='Launch GUI application')
    parser.add_argument('--image', type=str, help='Process a single image (CLI mode)')
    parser.add_argument('--train', action='store_true', help='Train the NER model')
    
    args = parser.parse_args()
    
    if args.metrics:
        show_model_metrics()
        return
    
    if args.train:
        print("Training NER model...")
        from ml_model import TokenAwareFieldExtractionSystem
        system = TokenAwareFieldExtractionSystem()
        texts, labels = system.load_training_data()
        if texts:
            system.train_model(texts, labels)
        else:
            print("No training data found!")
        return
    
    if args.image:
        if os.path.exists(args.image):
            process_image_cli(args.image)
        else:
            print(f"Image not found: {args.image}")
        return
    
    if args.gui:
        launch_gui()
        return
    
    # Interactive mode
    print("📄 Offline Document Extraction System")
    print("=" * 40)
    print("Options:")
    print("  1. Process single image (CLI)")
    print("  2. Launch GUI application")
    print("  3. Show model metrics")
    print("  4. Train NER model")
    print("  5. Exit")
    
    while True:
        choice = input("\nEnter choice (1-5): ").strip()
        
        if choice == '1':
            image_path = input("Enter image path: ").strip()
            if os.path.exists(image_path):
                process_image_cli(image_path)
            else:
                print(f"Image not found: {image_path}")
                
        elif choice == '2':
            print("Launching GUI...")
            launch_gui()
            break
            
        elif choice == '3':
            show_model_metrics()
            
        elif choice == '4':
            print("Training NER model...")
            from ml_model import TokenAwareFieldExtractionSystem
            system = TokenAwareFieldExtractionSystem()
            texts, labels = system.load_training_data()
            if texts:
                system.train_model(texts, labels)
            else:
                print("No training data found!")
            
        elif choice == '5':
            print("Goodbye!")
            break
            
        else:
            print("Invalid choice")

if __name__ == "__main__":
    main()