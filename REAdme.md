markdown
# Offline Document Field Extraction System

## Assignment Overview
**Company:** Xuno  
**Assigned To:** Aryan Karki  
**Timeline:** Oct 19-26, 2025  
**Objective:** Build a fully offline document scanning and information extraction pipeline

## 🎯 Features
- **🔒 100% Offline** - No cloud dependencies or API calls
- **🖼️ OpenCV Pre-processing** - Image enhancement, skew correction, document detection
- **📝 Tesseract OCR** - Local OCR with multiple PSM modes
- **🤖 Custom NER Model** - Transformer-based field extraction
- **🖥️ Dual Interface** - GUI (Tkinter) and CLI options

## 📋 Extracted Fields
- **SURNAME, GIVEN_NAMES, BIRTH_DATE, SEX, NATIONALITY**

## 🚀 Quick Start

### Prerequisites
```bash
# Install Tesseract OCR
# Ubuntu/Debian:
sudo apt-get install tesseract-ocr

# macOS:
brew install tesseract

# Windows (using Chocolatey):
choco install tesseract
Installation
bash
# Clone repository
git clone <your-repo-url>
cd OCR_Project

# Create virtual environment (optional but recommended)
python -m venv ocr-env
source ocr-env/bin/activate  # Linux/macOS
# OR
ocr-env\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt
Basic Usage
bash
# Launch GUI Application
python main.py --gui

# Process single image via CLI
python main.py --image path/to/document.jpg

# Train the NER model (required first time)
python main.py --train

# View performance metrics
python main.py --metrics
📊 Performance Metrics
Field	Precision	Recall	F1-Score	Status
BIRTH_DATE	0.916	0.897	0.906	✅ Excellent
SEX	0.826	0.662	0.735	✅ Good
NATIONALITY	0.866	0.392	0.540	⚠️ Needs Work
SURNAME	0.511	0.473	0.492	⚠️ Needs Work
GIVEN_NAMES	0.466	0.263	0.336	🔄 Improving
Overall Performance:

Macro F1-Score: 0.655

Weighted F1-Score: 0.831

🏗️ Technical Architecture
Pipeline Flow
text
Document Image 
    ↓
OpenCV Pre-processing (image_tuning.py)
    ↓
Tesseract OCR (ocr_extraction.py) 
    ↓
NER Field Extraction (ml_model.py)
    ↓
Structured JSON Output
Core Components
main.py - Main CLI entry point and pipeline orchestrator

gui_app.py - Tkinter-based graphical user interface

ml_model.py - Token-aware NER model (DistilBERT-based)

image_tuning.py - OpenCV image processing pipeline

ocr_extraction.py - Multi-mode OCR engine with PSM optimization

preprocessing.py - Dataset organization utilities

📁 Project Structure
text
OCR_Project/
├── main.py                 # Main application entry point
├── gui_app.py             # Graphical user interface
├── ml_model.py            # NER model training & inference
├── image_tuning.py        # OpenCV pre-processing pipeline
├── ocr_extraction.py      # Batch OCR extraction engine
├── preprocessing.py       # Data organization utilities
├── requirements.txt       # Python dependencies
└── README.md             # This file

data/                      # Data directories (create these)
├── raw/                  # Input document images
├── processed/            # Organized dataset
├── preprocessed/         # Enhanced images
├── ocr_extraction/       # OCR results
└── temp/                 # Session outputs

ner_field_model_token_aware/  # Trained model weights (auto-created)
🔧 Advanced Usage
Model Training
bash
# Train the NER model from scratch
python main.py --train

# Or run the training script directly
python ml_model.py
Custom Integration
python
from main import DocumentExtractionPipeline

# Initialize the pipeline
pipeline = DocumentExtractionPipeline()

# Process a document
results = pipeline.process_single_image("path/to/document.jpg")
print(results['extracted_fields'])
Batch Processing
The system automatically creates session directories for each processed document, storing:

Preprocessed images

OCR results (multiple PSM modes)

NER extraction results

Session summary JSON

🛠️ Development
Adding New Fields
Extend the label mapping in ml_model.py:

python
self.label2id = {
    # Existing labels...
    'B-NEW_FIELD': 11, 'I-NEW_FIELD': 12
}
Update training data format in data/training_data.json

Add rule-based patterns in the fallback system

Model Improvements
Add more training samples to data/training_data.json

Adjust hyperparameters in TokenAwareFieldExtractionSystem

Extend image augmentation in pre-processing

⚠️ Limitations & Notes
Current Focus: Optimized for European-style ID documents

Image Quality: Performance depends on input image resolution and clarity

Name Extraction: Accuracy for names needs improvement (currently ~0.4 F1)

Training Data: Requires adequate labeled data for new document types

Privacy: Ensure compliance with data protection regulations when processing personal documents
