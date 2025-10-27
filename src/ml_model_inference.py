import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer
from pathlib import Path
import re
from typing import List, Dict, Any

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

class TokenAwareNERInference:
    def __init__(self, model_dir="./ner_field_model_token_aware"):
        self.model_dir = Path(model_dir)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
        
        self.model = None
        self.tokenizer = None
        self.label_mapping = {
            0: 'O', 
            1: 'B-SURNAME', 2: 'I-SURNAME',
            3: 'B-GIVEN_NAME', 4: 'I-GIVEN_NAME',
            5: 'B-BIRTH_DATE', 6: 'I-BIRTH_DATE',
            7: 'B-NATIONALITY', 8: 'I-NATIONALITY',
            9: 'B-SEX', 10: 'I-SEX'
        }
        
    def load_model(self):
        """Load trained model and tokenizer for inference"""
        model_path = self.model_dir / "ner_model.pth"
        if not model_path.exists():
            raise FileNotFoundError(f"No trained model found at {model_path}")
        
        # Load tokenizer first
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir)
        except:
            print("Warning: Could not load saved tokenizer, using default")
            self.tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
        
        # Load model checkpoint
        checkpoint = torch.load(model_path, map_location=self.device)
        self.model = TokenAwareNERFieldExtractor(
            num_labels=checkpoint['model_config']['num_labels']
        )
        
        # Load state dict with error handling
        model_state_dict = self.model.state_dict()
        pretrained_state_dict = checkpoint['model_state_dict']
        
        filtered_pretrained_state_dict = {}
        for key, value in pretrained_state_dict.items():
            if key in model_state_dict and model_state_dict[key].shape == value.shape:
                filtered_pretrained_state_dict[key] = value
        
        self.model.load_state_dict(filtered_pretrained_state_dict, strict=False)
        self.model.to(self.device)
        self.model.eval()
        
        print(f"Model loaded successfully from {model_path}")
        return True
    
    def preprocess_text(self, text: str) -> str:
        """Clean and preprocess input text"""
        if isinstance(text, list):
            # Handle list of OCR elements
            high_conf_elements = [
                elem for elem in text 
                if isinstance(elem, dict) and 
                elem.get('confidence', 0) > 30 and 
                len(elem.get('text', '').strip()) > 1
            ]
            if not high_conf_elements:
                return ""
            clean_text = " ".join([elem['text'].strip() for elem in high_conf_elements])
        else:
            # Handle raw text
            clean_text = text
        
        # Clean the text
        words = clean_text.split()
        clean_words = []
        
        for word in words:
            clean_word = word.strip()
            if (len(clean_word) >= 2 and 
                not re.match(r'^[^a-zA-Z0-9ćčšžđĆČŠŽĐ\.\-]+$', clean_word) and
                clean_word not in ['|', '\\', '/', '~', '`', '..', '...']):
                clean_words.append(clean_word)
        
        return " ".join(clean_words)
    
    def predict(self, text: str, max_length: int = 128):
        """Run inference on input text"""
        if self.model is None:
            self.load_model()
        
        # Preprocess text
        processed_text = self.preprocess_text(text)
        if not processed_text:
            return {}
        
        # Tokenize
        encoding = self.tokenizer(
            processed_text,
            max_length=max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt',
            return_offsets_mapping=True
        )
        
        # Run model inference
        with torch.no_grad():
            input_ids = encoding['input_ids'].to(self.device)
            attention_mask = encoding['attention_mask'].to(self.device)
            
            _, logits = self.model(input_ids=input_ids, attention_mask=attention_mask)
            predictions = torch.argmax(logits, dim=-1)
        
        # Decode predictions
        extracted_fields = self.decode_predictions(
            processed_text, 
            encoding, 
            predictions[0].cpu().numpy()
        )
        
        # Map to final field names
        field_mapping = {
            'SURNAME': 'SURNAME',
            'GIVEN_NAME': 'Given names',
            'BIRTH_DATE': 'Birth Date',
            'NATIONALITY': 'Nationality', 
            'SEX': 'Sex'
        }
        
        final_results = {}
        for entity_type, field_name in field_mapping.items():
            final_results[field_name] = extracted_fields.get(entity_type, "").strip()
        
        return final_results
    
    def decode_predictions(self, text: str, encoding: Dict, predictions: List[int]) -> Dict[str, str]:
        """Decode model predictions into extracted fields"""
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
            entity_type = self.label_mapping.get(pred_id, 'O')
            
            if entity_type.startswith('B-'):
                if current_entity:
                    entity_groups.setdefault(current_entity, []).extend(current_tokens)
                
                current_entity = entity_type.replace('B-', '').replace('I-', '')
                current_tokens = [(start, end)]
                
            elif entity_type.startswith('I-') and current_entity:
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

        # Reconstruct text for each entity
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
    
    def batch_predict(self, texts: List[str], batch_size: int = 8) -> List[Dict[str, str]]:
        """Run inference on multiple texts"""
        results = []
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            batch_results = [self.predict(text) for text in batch_texts]
            results.extend(batch_results)
        return results

# Usage example
def main():
    # Initialize inference system
    inference_system = TokenAwareNERInference("./ner_field_model_token_aware")
    
    # Example 1: Process OCR elements
    ocr_elements = [
        {'text': 'SURNAME', 'confidence': 95},
        {'text': 'Radojković', 'confidence': 90},
        {'text': 'GIVEN', 'confidence': 92},
        {'text': 'NAMES', 'confidence': 91},
        {'text': 'Lana', 'confidence': 94},
        {'text': '25.01.1992', 'confidence': 96},
        {'text': 'HRV', 'confidence': 89},
        {'text': 'F', 'confidence': 98},
    ]
    
    result1 = inference_system.predict(ocr_elements)
    print("OCR Elements Result:", result1)
    
    # Example 2: Process raw text
    raw_text = "SURNAME Radojković GIVEN NAMES Lana 25.01.1992 HRV F"
    result2 = inference_system.predict(raw_text)
    print("Raw Text Result:", result2)
    
    # Example 3: Batch processing
    multiple_texts = [
        "SURNAME Radojković GIVEN NAMES Lana 25.01.1992 HRV F",
        "SURNAME Smith GIVEN NAMES John 15.03.1985 USA M"
    ]
    batch_results = inference_system.batch_predict(multiple_texts)
    print("Batch Results:", batch_results)
