import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import json
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup
from sklearn.metrics import precision_recall_fscore_support, classification_report
import numpy as np
from pathlib import Path
import re
from typing import Dict, List, Any, Optional
import warnings
warnings.filterwarnings('ignore')

class TokenAwareNERFieldExtractor(nn.Module):
    def __init__(self, num_labels, model_name="distilbert-base-uncased", dropout_rate=0.1):
        super(TokenAwareNERFieldExtractor, self).__init__()
        self.num_labels = num_labels
        
        self.bert = AutoModel.from_pretrained(model_name)
        self.dropout = nn.Dropout(dropout_rate)
        self.classifier = nn.Linear(self.bert.config.hidden_size, num_labels)
        
    def forward(self, input_ids, attention_mask, labels=None):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        sequence_output = outputs.last_hidden_state
        
        sequence_output = self.dropout(sequence_output)
        logits = self.classifier(sequence_output)
        
        loss = None
        if labels is not None:
            loss_fct = nn.CrossEntropyLoss(ignore_index=-100)
            if attention_mask is not None:
                active_loss = attention_mask.view(-1) == 1
                active_logits = logits.view(-1, self.num_labels)
                active_labels = torch.where(
                    active_loss, labels.view(-1), torch.tensor(loss_fct.ignore_index).type_as(labels)
                )
                loss = loss_fct(active_logits, active_labels)
            else:
                loss = loss_fct(logits.view(-1, self.num_labels), labels.view(-1))
        
        return loss, logits

class TokenAwareNERDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
        
        self.label2id = {
            'O': 0, 
            'B-SURNAME': 1, 'I-SURNAME': 2,
            'B-GIVEN_NAME': 3, 'I-GIVEN_NAME': 4,
            'B-BIRTH_DATE': 5, 'I-BIRTH_DATE': 6,
            'B-NATIONALITY': 7, 'I-NATIONALITY': 8,
            'B-SEX': 9, 'I-SEX': 10
        }
        self.id2label = {v: k for k, v in self.label2id.items()}
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = self.texts[idx]
        labels_dict = self.labels[idx]
        
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt',
            return_offsets_mapping=True
        )
        
        token_labels = self.token_aware_label_alignment(encoding, labels_dict, text)
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(token_labels, dtype=torch.long)
        }
    
    def token_aware_label_alignment(self, encoding, labels_dict, text):

        offsets = encoding['offset_mapping'][0]
        token_labels = [0] * len(offsets)
        
        text_lower = text.lower()
        
        field_to_entity = {
            'SURNAME': 'SURNAME',
            'GIVEN_NAMES': 'GIVEN_NAME',  
            'BIRTH_DATE': 'BIRTH_DATE',
            'NATIONALITY': 'NATIONALITY',
            'SEX': 'SEX'
        }
        
        for field, entity_type in field_to_entity.items():
            if field not in labels_dict or not labels_dict[field]:
                continue
                
            entity_value = str(labels_dict[field]).strip()
            if not entity_value:
                continue
            
            clean_entity = self.clean_text(entity_value).lower()
            if not clean_entity:
                continue

            entity_words = clean_entity.split()
            text_words = text_lower.split()

            for i in range(len(text_words) - len(entity_words) + 1):
                if text_words[i:i+len(entity_words)] == entity_words:
                    word_start_pos = self.find_word_position(text_lower, text_words[i])
                    word_end_pos = self.find_word_position(text_lower, text_words[i+len(entity_words)-1]) + len(text_words[i+len(entity_words)-1])

                    entity_tokens = []
                    for token_idx, (token_start, token_end) in enumerate(offsets):
                        if token_start == 0 and token_end == 0:
                            continue

                        if token_start >= word_start_pos and token_end <= word_end_pos:
                            entity_tokens.append((token_idx, token_start, token_end))

                    if entity_tokens:
                        entity_tokens.sort(key=lambda x: x[1])
                        for idx, (token_idx, _, _) in enumerate(entity_tokens):
                            is_beginning = (idx == 0)
                            prefix = 'B-' if is_beginning else 'I-'
                            label_id = self.label2id.get(f'{prefix}{entity_type}', 0)
                            token_labels[token_idx] = label_id

        for i, (start, end) in enumerate(offsets):
            if start == 0 and end == 0:
                token_labels[i] = -100
        
        return token_labels
    
    def find_word_position(self, text, word):
        """Find the starting position of a word in text"""
        return text.find(word)
    
    def clean_text(self, text):
        """Clean text while preserving meaningful content"""
        cleaned = re.sub(r'\s+', ' ', text.strip())
        return cleaned

class TokenAwareFieldExtractionSystem:
    def __init__(self, model_dir="./ner_field_model_token_aware"):
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(exist_ok=True)

        self.tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
        
        self.model = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
    
    def load_training_data(self, training_data_path="data/training_data.json"):
        print("Loading training data...")
        
        try:
            with open(training_data_path, 'r', encoding='utf-8') as f:
                training_data = json.load(f)
            print(f"Loaded {len(training_data)} training records")
        except Exception as e:
            print(f"Error loading training data: {e}")
            return [], []
        
        texts = []
        labels_list = []
        
        field_mapping = {
            'SURNAME': 'SURNAME',
            'Given names': 'GIVEN_NAMES',  
            'Birth Date': 'BIRTH_DATE',
            'Nationality': 'NATIONALITY',
            'Sex': 'SEX'
        }
        
        successful_samples = 0
        
        for item in training_data:
            file_name = item['file_name']
            file_stem = Path(file_name).stem
            
            ocr_dir = self.find_ocr_directory(file_stem)
            if not ocr_dir:
                continue
            
            best_ocr_text = self.get_best_ocr_text(ocr_dir)
            if not best_ocr_text:
                continue
            
            document_labels = {}
            for json_field, model_field in field_mapping.items():
                if json_field in item and item[json_field] is not None:
                    document_labels[model_field] = item[json_field]
            
            if document_labels:
                texts.append(best_ocr_text)
                labels_list.append(document_labels)
                successful_samples += 1
        
        print(f"Prepared {successful_samples} training samples")

        if texts:
            print(f"\nSample training text: {texts[0][:200]}...")
            print(f"Sample labels: {labels_list[0]}")
        
        return texts, labels_list
    
    def find_ocr_directory(self, file_stem):
        """Find OCR directory"""
        possible_paths = [
            Path("data/ocr_extraction/front") / file_stem,
            Path("../data/ocr_extraction/front") / file_stem,
            Path("data/ocr_extraction") / file_stem,
            Path("../data/ocr_extraction") / file_stem
        ]
        
        for path in possible_paths:
            if path.exists():
                return path
        return None
    
    def get_best_ocr_text(self, ocr_dir):
        """Get the best OCR text"""
        best_text = ""
        best_score = 0
        
        psm_modes = ['3', '11', '12']
        
        for psm_mode in psm_modes:
            ocr_file = ocr_dir / f"psm_{psm_mode}.json"
            if not ocr_file.exists():
                continue
                
            try:
                with open(ocr_file, 'r', encoding='utf-8') as f:
                    ocr_data = json.load(f)
                
                elements = ocr_data.get('text_elements', [])
                if not elements:
                    continue
                
                total_confidence = 0
                valid_elements = 0
                text_parts = []
                
                for elem in elements:
                    confidence = elem.get('confidence', 0)
                    text = elem.get('text', '').strip()
                    
                    if text and len(text) > 1 and confidence > 10:
                        total_confidence += confidence
                        valid_elements += 1
                        text_parts.append(text)
                
                if valid_elements == 0:
                    continue
                
                avg_confidence = total_confidence / valid_elements
                ocr_text = " ".join(text_parts)
                
                clean_text = self.clean_ocr_text(ocr_text)
                
                score = avg_confidence * len(clean_text) / 1000
                
                if score > best_score and len(clean_text) > 10:
                    best_text = clean_text
                    best_score = score
                    
            except Exception as e:
                continue
        
        return best_text
    
    def clean_ocr_text(self, text):
        """Clean OCR text while preserving special characters in names"""

        words = text.split()
        clean_words = []
        
        for word in words:
            clean_word = word.strip()

            if (len(clean_word) >= 2 and 
                not re.match(r'^[^a-zA-Z0-9ćčšžđĆČŠŽĐ\.\-]+$', clean_word) and
                clean_word not in ['|', '\\', '/', '~', '`', '..', '...']):
                clean_words.append(clean_word)
        
        return " ".join(clean_words)
    
    def train_model(self, texts, labels, num_epochs=15, batch_size=4, train_ratio=0.8):
        """Train the model"""
        print(f"\n=== TRAINING MODEL ===")
        
        if not texts:
            print("No training data available!")
            return
        
        split_idx = int(len(texts) * train_ratio)
        train_texts, val_texts = texts[:split_idx], texts[split_idx:]
        train_labels, val_labels = labels[:split_idx], labels[split_idx:]
        
        print(f"Training samples: {len(train_texts)}, Validation samples: {len(val_texts)}")
        
        train_dataset = TokenAwareNERDataset(train_texts, train_labels, self.tokenizer)
        val_dataset = TokenAwareNERDataset(val_texts, val_labels, self.tokenizer)
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        
        self.model = TokenAwareNERFieldExtractor(num_labels=len(train_dataset.label2id))
        self.model.to(self.device)
        
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=2e-5, weight_decay=0.01)
        
        total_steps = len(train_loader) * num_epochs
        scheduler = get_linear_schedule_with_warmup(
            optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps
        )
        
        best_f1 = 0
        patience = 5
        no_improvement = 0
        
        for epoch in range(num_epochs):
            print(f"\nEpoch {epoch + 1}/{num_epochs}")

            self.model.train()
            total_loss = 0
            for batch_idx, batch in enumerate(train_loader):
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                batch_labels = batch['labels'].to(self.device)
                
                optimizer.zero_grad()
                loss, _ = self.model(input_ids=input_ids, attention_mask=attention_mask, labels=batch_labels)
                
                if loss is not None:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    optimizer.step()
                    scheduler.step()
                    total_loss += loss.item()
                
                if batch_idx % 10 == 0 and loss is not None:
                    print(f"  Batch {batch_idx}, Loss: {loss.item():.4f}")

            precision, recall, f1, report = self.evaluate_model(val_loader)
            avg_loss = total_loss / len(train_loader)
            
            print(f"Epoch {epoch + 1} Results:")
            print(f"  Loss: {avg_loss:.4f}")
            print(f"  Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}")
            
            if f1 > best_f1:
                best_f1 = f1
                no_improvement = 0
                self.save_model()
                print(f"  ✓ New best model saved (F1: {f1:.4f})")
            else:
                no_improvement += 1
            
            if no_improvement >= patience:
                print(f"Early stopping at epoch {epoch + 1}")
                break

        self.load_best_model()
        print(f"\nTraining completed! Best F1: {best_f1:.4f}")
        
        final_precision, final_recall, final_f1, final_report = self.evaluate_model(val_loader)
        print(f"\n=== FINAL VALIDATION RESULTS ===")
        print(f"Precision: {final_precision:.4f}")
        print(f"Recall: {final_recall:.4f}")
        print(f"F1-Score: {final_f1:.4f}")
    
    def evaluate_model(self, test_loader):
        """Evaluate model"""
        if self.model is None:
            return 0, 0, 0, "No model"
            
        self.model.eval()
        all_predictions = []
        all_labels = []
        
        with torch.no_grad():
            for batch in test_loader:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                _, logits = self.model(input_ids=input_ids, attention_mask=attention_mask)
                predictions = torch.argmax(logits, dim=-1)
                
                mask = labels != -100
                valid_predictions = predictions[mask]
                valid_labels = labels[mask]
                
                all_predictions.extend(valid_predictions.cpu().numpy())
                all_labels.extend(valid_labels.cpu().numpy())
        
        if len(all_predictions) == 0:
            return 0, 0, 0, "No predictions"
        
        entity_mask = np.array(all_labels) != 0
        entity_predictions = np.array(all_predictions)[entity_mask]
        entity_labels = np.array(all_labels)[entity_mask]
        
        if len(entity_predictions) == 0:
            return 0, 0, 0, "No entity predictions"
        
        precision, recall, f1, _ = precision_recall_fscore_support(
            entity_labels, entity_predictions, average='macro', zero_division=0
        )
        
        entity_classes = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        label_names = {
            1: 'B-SURNAME', 2: 'I-SURNAME',
            3: 'B-GIVEN_NAME', 4: 'I-GIVEN_NAME', 
            5: 'B-BIRTH_DATE', 6: 'I-BIRTH_DATE',
            7: 'B-NATIONALITY', 8: 'I-NATIONALITY',
            9: 'B-SEX', 10: 'I-SEX'
        }
        
        target_names = [label_names[i] for i in entity_classes if i in label_names]
        
        report = classification_report(
            entity_labels, entity_predictions, 
            labels=entity_classes,
            target_names=target_names,
            zero_division=0,
            digits=4
        )
        
        return precision, recall, f1, report
    
    def save_model(self):
        """Save model and tokenizer"""
        if self.model is None:
            return
            
        model_path = self.model_dir / "ner_model.pth"
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'model_config': {
                'num_labels': self.model.num_labels,
                'model_name': 'distilbert-base-uncased'
            }
        }, model_path)
        
        self.tokenizer.save_pretrained(self.model_dir)
        print(f"Model saved to {model_path}")
    
    def load_best_model(self):
        """Load the best model - use this instead of load_model during training"""
        model_path = self.model_dir / "ner_model.pth"
        if not model_path.exists():
            print(f"No trained model found at {model_path}")
            return False
            
        checkpoint = torch.load(model_path, map_location=self.device)

        self.model = TokenAwareNERFieldExtractor(
            num_labels=checkpoint['model_config']['num_labels']
        )

        model_state_dict = self.model.state_dict()
        pretrained_state_dict = checkpoint['model_state_dict']

        filtered_pretrained_state_dict = {}
        for key, value in pretrained_state_dict.items():
            if key in model_state_dict and model_state_dict[key].shape == value.shape:
                filtered_pretrained_state_dict[key] = value
            elif 'embedding' in key:
                print(f"Skipping {key} due to size mismatch")
                continue
        
        # Load the filtered state dict
        self.model.load_state_dict(filtered_pretrained_state_dict, strict=False)
        self.model.to(self.device)
        self.model.eval()
        
        print(f"Best model loaded from {model_path}")
        return True
    
    def load_model(self):
        """Load model for inference - use this after training is complete"""
        model_path = self.model_dir / "ner_model.pth"
        if not model_path.exists():
            print(f"No trained model found at {model_path}")
            return False
            
        checkpoint = torch.load(model_path, map_location=self.device)
        self.model = TokenAwareNERFieldExtractor(
            num_labels=checkpoint['model_config']['num_labels']
        )
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
        self.model.eval()
        
        # Reload tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir)
        
        print(f"Model loaded from {model_path}")
        return True
    
    def extract_fields(self, ocr_elements):
        """Extract fields with improved token handling"""
        if self.model is None:
            if not self.load_model():
                return {}
        
        self.model.eval()
        
        high_conf_elements = [
            elem for elem in ocr_elements 
            if elem.get('confidence', 0) > 30 and len(elem.get('text', '').strip()) > 1
        ]
        
        if not high_conf_elements:
            return {}
        
        clean_text = " ".join([elem['text'].strip() for elem in high_conf_elements])
        clean_text = self.clean_ocr_text(clean_text)
        
        if not clean_text:
            return {}
        
        print(f"DEBUG - Processing text: {clean_text}")
        
        encoding = self.tokenizer(
            clean_text,
            max_length=128,
            padding='max_length',
            truncation=True,
            return_tensors='pt',
            return_offsets_mapping=True
        )
        
        with torch.no_grad():
            input_ids = encoding['input_ids'].to(self.device)
            attention_mask = encoding['attention_mask'].to(self.device)
            
            _, logits = self.model(input_ids=input_ids, attention_mask=attention_mask)
            predictions = torch.argmax(logits, dim=-1)
        
        extracted = self.smart_decode_predictions(clean_text, encoding, predictions[0].cpu().numpy())
        
        field_mapping = {
            'SURNAME': 'SURNAME',
            'GIVEN_NAME': 'Given names',
            'BIRTH_DATE': 'Birth Date',
            'NATIONALITY': 'Nationality', 
            'SEX': 'Sex'
        }
        
        final_fields = {}
        for entity_type, field_name in field_mapping.items():
            final_fields[field_name] = extracted.get(entity_type, "").strip()
        
        return final_fields
    
    def smart_decode_predictions(self, text, encoding, predictions):
        """Smart decoding that handles tokenization artifacts"""
        offsets = encoding['offset_mapping'][0]
        extracted = {}

        entity_groups = {}
        current_entity = None
        current_tokens = []
        
        for i, (start, end) in enumerate(offsets):
            if start == 0 and end == 0:  # Padding
                if current_entity:
                    entity_groups.setdefault(current_entity, []).extend(current_tokens)
                    current_entity = None
                    current_tokens = []
                continue
            
            pred_id = predictions[i]
            entity_type = self.get_entity_type(pred_id)
            
            if entity_type.startswith('B-'):
                if current_entity:
                    entity_groups.setdefault(current_entity, []).extend(current_tokens)
                
                current_entity = entity_type.replace('B-', '').replace('I-', '')
                current_tokens = [(start, end)]
                
            elif entity_type.startswith('I-') and current_entity:
                # Check if continues same entity
                expected_type = current_entity
                actual_type = entity_type.replace('I-', '')
                
                if expected_type == actual_type:
                    current_tokens.append((start, end))
                else:
                    if current_entity:
                        entity_groups.setdefault(current_entity, []).extend(current_tokens)
                    current_entity = actual_type
                    current_tokens = [(start, end)]
                    
            elif entity_type == 'O' and current_entity:
                entity_groups.setdefault(current_entity, []).extend(current_tokens)
                current_entity = None
                current_tokens = []
        
        if current_entity:
            entity_groups.setdefault(current_entity, []).extend(current_tokens)

        for entity_type, tokens in entity_groups.items():
            if not tokens:
                continue

            tokens.sort(key=lambda x: x[0])

            reconstructed = ""
            prev_end = -1
            
            for start, end in tokens:
                token_text = text[start:end]

                if prev_end != -1 and start > prev_end:
                    reconstructed += " " + token_text
                else:
                    if (prev_end != -1 and 
                        reconstructed and 
                        reconstructed[-1].isalpha() and 
                        token_text and 
                        token_text[0].isalpha()):
                        reconstructed += token_text
                    else:
                        reconstructed += token_text
                
                prev_end = end
            
            extracted[entity_type] = reconstructed
        
        return extracted
    
    def get_entity_type(self, pred_id):
        """Convert prediction ID to entity type"""
        entity_types = {
            0: 'O', 
            1: 'B-SURNAME', 2: 'I-SURNAME',
            3: 'B-GIVEN_NAME', 4: 'I-GIVEN_NAME',
            5: 'B-BIRTH_DATE', 6: 'I-BIRTH_DATE',
            7: 'B-NATIONALITY', 8: 'I-NATIONALITY',
            9: 'B-SEX', 10: 'I-SEX'
        }
        return entity_types.get(pred_id, 'O')
    
    def test_system(self):
        """Test with better sample data"""
        print("\n=== SYSTEM TEST ===")
        
        test_ocr = [
            {'text': 'SURNAME', 'confidence': 95},
            {'text': 'Radojković', 'confidence': 90},
            {'text': 'GIVEN', 'confidence': 92},
            {'text': 'NAMES', 'confidence': 91},
            {'text': 'Lana', 'confidence': 94},
            {'text': '25.01.1992', 'confidence': 96},
            {'text': 'HRV', 'confidence': 89},
            {'text': 'F', 'confidence': 98},
        ]
        
        result = self.extract_fields(test_ocr)
        print("Extraction results:")
        for field, value in result.items():
            print(f"  {field}: '{value}'")

def main():
    print("Starting TOKEN-AWARE NER Field Extraction Training")
    
    system = TokenAwareFieldExtractionSystem()
    
    texts, labels = system.load_training_data()
    
    if not texts:
        print("No suitable training data found!")
        return
    
    system.train_model(texts, labels, num_epochs=15, batch_size=4)
    system.test_system()
