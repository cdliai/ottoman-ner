"""
Ottoman NER Core Module

Simple and unified interface for Ottoman Turkish Named Entity Recognition.
"""

import torch
import inspect
from collections.abc import Mapping
import json
import logging
from typing import List, Dict, Optional, Any, Union
from pathlib import Path
from transformers import (
    AutoConfig, AutoTokenizer, AutoModelForTokenClassification, 
    TrainingArguments, Trainer, DataCollatorForTokenClassification
)
from datasets import Dataset
import numpy as np
from seqeval.metrics import classification_report, f1_score, precision_score, recall_score

logger = logging.getLogger(__name__)

DEFAULT_PRETRAINED_MODEL = "fatihburakkaragoz/ottoman-ner-latin"


def _json_default(value):
    """json.dump fallback for numpy scalars/arrays (seqeval reports use them)."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _checkpoint_labels(model_name: str) -> List[str]:
    """Labels of an existing token-classification checkpoint, in id order.

    Returns [] for base models (no head, or only the default LABEL_n names)
    or if the config can't be read.
    """
    try:
        id2label = AutoConfig.from_pretrained(model_name).id2label or {}
    except Exception:
        return []
    labels = [id2label[i] for i in sorted(id2label, key=int)]
    if not labels or all(str(label).startswith("LABEL_") for label in labels):
        return []
    return labels


def _accepts(func, name: str) -> bool:
    """True if ``func`` takes a keyword argument called ``name``."""
    return name in inspect.signature(func).parameters


# transformers 4.46 renamed TrainingArguments(evaluation_strategy=...) to
# eval_strategy and Trainer(tokenizer=...) to processing_class; v5 dropped
# the old names. Pick whichever the installed version understands.
_EVAL_STRATEGY_ARG = (
    "eval_strategy" if _accepts(TrainingArguments.__init__, "eval_strategy")
    else "evaluation_strategy"
)
_TOKENIZER_ARG = (
    "processing_class" if _accepts(Trainer.__init__, "processing_class")
    else "tokenizer"
)
# v5 also dropped warmup_ratio; warmup_steps now takes a float in [0, 1)
# meaning the same thing.
_HAS_WARMUP_RATIO = _accepts(TrainingArguments.__init__, "warmup_ratio")


def _warmup_kwargs(training_config: Dict[str, Any]) -> Dict[str, Any]:
    # Same precedence as transformers 4.x: a positive warmup_steps wins,
    # otherwise warmup_ratio applies.
    steps = training_config.get("warmup_steps", 0) or 0
    if steps > 0:
        return {"warmup_steps": int(steps)}
    ratio = float(training_config.get("warmup_ratio", 0.1))
    if _HAS_WARMUP_RATIO:
        return {"warmup_ratio": ratio}
    # v5: warmup_steps takes a ratio only as a float in [0, 1); 1.0 would
    # mean "one step", so cap a full-length warmup just below 1.
    return {"warmup_steps": min(ratio, 0.999)}


class OttomanNER:
    """
    Simple Ottoman Turkish Named Entity Recognition interface.
    
    Provides unified access to training, evaluation, and prediction functionality.
    """
    
    def __init__(self, default_model: Optional[str] = DEFAULT_PRETRAINED_MODEL):
        """Initialize the Ottoman NER system.
        
        Args:
            default_model: Optional default model identifier to fall back to when
                `load_model` is called without arguments.
        """
        self.model = None
        self.tokenizer = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.default_model_path = default_model or DEFAULT_PRETRAINED_MODEL
        
        # Default label mappings (BIO format)
        self.default_labels = ["O", "B-PER", "I-PER", "B-LOC", "I-LOC", "B-ORG", "I-ORG", "B-MISC", "I-MISC"]
        self.label2id = {label: i for i, label in enumerate(self.default_labels)}
        self.id2label = {i: label for i, label in enumerate(self.default_labels)}
    
    def load_model(self, model_path: Optional[str] = None):
        """Load a trained model from path or Hugging Face Hub identifier."""
        model_identifier = model_path or self.default_model_path
        model_path_obj = Path(model_identifier)
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_identifier))
        
        # Load model
        self.model = AutoModelForTokenClassification.from_pretrained(str(model_identifier))
        self.model.to(self.device)
        self.model.eval()
        
        # Pull label mappings from model config when available
        config_id2label = getattr(self.model.config, "id2label", None)
        if config_id2label:
            self.id2label = {
                int(k): v for k, v in config_id2label.items()
            }
            self.label2id = {
                label: idx for idx, label in self.id2label.items()
            }

        config_label2id = getattr(self.model.config, "label2id", None)
        if config_label2id:
            self.label2id.update(config_label2id)
            self.id2label = {idx: label for label, idx in self.label2id.items()}
        
        # Load label mappings if available
        label_file = model_path_obj / "label_mappings.json"
        if model_path_obj.exists() and label_file.exists():
            with open(label_file, 'r', encoding='utf-8') as f:
                mappings = json.load(f)
                # Convert string keys to integers for id2label
                self.id2label = {int(k): v for k, v in mappings['id2label'].items()}
                self.label2id = mappings['label2id']
        
        logger.info(f"✅ Model loaded from {model_identifier}")
    
    def _max_input_length(self) -> int:
        """Longest input (in subword tokens) the loaded model accepts."""
        config = self.model.config
        limit = getattr(config, "max_position_embeddings", None) or 512
        # RoBERTa-style models (XLM-R, CamemBERT, ...) start position ids at
        # padding_idx + 1, so 514 configured positions hold only 512 tokens.
        model_type = getattr(config, "model_type", "") or ""
        if "roberta" in model_type or model_type in ("camembert", "longformer"):
            limit -= (getattr(config, "pad_token_id", None) or 1) + 1
        tokenizer_limit = getattr(self.tokenizer, "model_max_length", None)
        # tokenizers without a configured limit report a huge sentinel value
        if tokenizer_limit and tokenizer_limit < 100_000:
            limit = min(limit, tokenizer_limit)
        return int(limit)

    def _predict_word_labels(self, tokens: List[str], batch_size: int = 8):
        """Return one (label, confidence) per word, for texts of any length.

        Text longer than the model's input limit is split into overlapping
        windows; previously everything past the first window was silently
        labelled "O". Each word takes the prediction from the window in which
        its first subword has the most context on both sides.
        """
        max_length = self._max_input_length()
        encoding = self.tokenizer(
            tokens,
            is_split_into_words=True,
            truncation=True,
            max_length=max_length,
            stride=min(64, max_length // 4),
            return_overflowing_tokens=True,
            padding=True,
            return_tensors="pt",
        )
        n_windows = encoding["input_ids"].shape[0]
        model_keys = [k for k in ("input_ids", "attention_mask", "token_type_ids") if k in encoding]

        labels = ["O"] * len(tokens)
        confidences = [0.0] * len(tokens)
        # how far each word's chosen occurrence sits from its window's edge;
        # -1 = not labelled yet
        best_margin = [-1] * len(tokens)

        for start in range(0, n_windows, batch_size):
            batch = {k: encoding[k][start:start + batch_size].to(self.device) for k in model_keys}
            with torch.no_grad():
                probabilities = torch.softmax(self.model(**batch).logits, dim=-1)
            predicted_ids = probabilities.argmax(dim=-1)

            for offset in range(probabilities.shape[0]):
                word_ids = encoding.word_ids(batch_index=start + offset)
                positions = [i for i, w in enumerate(word_ids) if w is not None]
                first, last = positions[0], positions[-1]
                previous_word_id = None
                for idx, word_id in enumerate(word_ids):
                    if word_id is None or word_id == previous_word_id:
                        continue
                    previous_word_id = word_id
                    # prefer the window where the word has the most context on
                    # both sides, so the stride overlap isn't wasted
                    margin = min(idx - first, last - idx)
                    if margin <= best_margin[word_id]:
                        continue
                    label_id = predicted_ids[offset][idx].item()
                    labels[word_id] = self.id2label.get(label_id, "O")
                    confidences[word_id] = probabilities[offset][idx][label_id].item()
                    best_margin[word_id] = margin

        if min(best_margin, default=0) < 0:
            logger.debug("Some words produced no subword tokens; labelled them 'O'.")
        return labels, confidences

    def predict(self, text: str) -> List[Dict[str, Any]]:
        """Make predictions on a single text."""
        if not self.model or not self.tokenizer:
            raise ValueError("Model not loaded. Call load_model() first.")
        
        # Tokenize (word-level alignment)
        tokens = text.split()
        if not tokens:
            return []

        predicted_labels, token_confidences = self._predict_word_labels(tokens)

        # Extract entities with averaged confidence over their tokens
        entities = []
        current_entity = None

        for i, (token, label, confidence) in enumerate(zip(tokens, predicted_labels, token_confidences)):
            if label.startswith('B-'):
                if current_entity:
                    current_entity['confidence'] = float(np.mean(current_entity.pop('_scores')))
                    entities.append(current_entity)
                current_entity = {
                    'text': token,
                    'label': label[2:],  # Remove B- prefix
                    'start': i,
                    'end': i + 1,
                    '_scores': [confidence]
                }
            elif label.startswith('I-'):
                entity_label = label[2:]
                if current_entity and current_entity['label'] == entity_label:
                    current_entity['text'] += ' ' + token
                    current_entity['end'] = i + 1
                    current_entity['_scores'].append(confidence)
                else:
                    # Treat stray I- as B-
                    if current_entity:
                        current_entity['confidence'] = float(np.mean(current_entity.pop('_scores')))
                        entities.append(current_entity)
                    current_entity = {
                        'text': token,
                        'label': entity_label,
                        'start': i,
                        'end': i + 1,
                        '_scores': [confidence]
                    }
            else:
                if current_entity:
                    current_entity['confidence'] = float(np.mean(current_entity.pop('_scores')))
                    entities.append(current_entity)
                    current_entity = None

        if current_entity:
            current_entity['confidence'] = float(np.mean(current_entity.pop('_scores')))
            entities.append(current_entity)

        return entities
    
    def load_conll_data(self, file_path: str) -> Dataset:
        """Load CoNLL format data."""
        sentences = []
        labels = []
        
        current_tokens = []
        current_labels = []
        
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    if current_tokens:
                        sentences.append(current_tokens)
                        labels.append(current_labels)
                        current_tokens = []
                        current_labels = []
                else:
                    parts = line.split()
                    if len(parts) >= 2:
                        token = parts[0]
                        label = parts[-1]  # Last column is label
                        current_tokens.append(token)
                        current_labels.append(label)
        
        # Add final sentence if exists
        if current_tokens:
            sentences.append(current_tokens)
            labels.append(current_labels)
        
        return Dataset.from_dict({
            'tokens': sentences,
            'ner_tags': labels
        })
    
    def tokenize_and_align_labels(self, examples):
        """Tokenize and align labels for training."""
        tokenized_inputs = self.tokenizer(
            examples["tokens"],
            truncation=True,
            is_split_into_words=True,
            padding=True
        )
        
        labels = []
        o_label_id = self.label2id.get("O", 0)
        for i, label in enumerate(examples["ner_tags"]):
            word_ids = tokenized_inputs.word_ids(batch_index=i)
            label_ids = []
            previous_word_idx = None
            
            for word_idx in word_ids:
                if word_idx is None:
                    label_ids.append(-100)
                elif word_idx != previous_word_idx:
                    label_ids.append(self.label2id.get(label[word_idx], o_label_id))
                else:
                    label_ids.append(-100)
                previous_word_idx = word_idx
            
            labels.append(label_ids)
        
        tokenized_inputs["labels"] = labels
        return tokenized_inputs
    
    def compute_metrics(self, eval_pred):
        """Compute evaluation metrics."""
        predictions, labels = eval_pred
        predictions = np.argmax(predictions, axis=2)
        
        # Remove ignored index (special tokens)
        true_predictions = [
            [self.id2label.get(p, "O") for (p, l) in zip(prediction, label) if l != -100]
            for prediction, label in zip(predictions, labels)
        ]
        true_labels = [
            [self.id2label.get(l, "O") for (p, l) in zip(prediction, label) if l != -100]
            for prediction, label in zip(predictions, labels)
        ]
        
        results = {
            "precision": precision_score(true_labels, true_predictions),
            "recall": recall_score(true_labels, true_predictions),
            "f1": f1_score(true_labels, true_predictions),
        }
        
        return results
    
    def train_from_config(self, config: Union[Dict[str, Any], str, Path]) -> Dict[str, Any]:
        """Train a model from a config dict or the path to a JSON config file."""
        if not isinstance(config, Mapping):
            with open(config, "r", encoding="utf-8") as f:
                config = json.load(f)

        logger.info("🚂 Starting training...")
        
        # Extract configuration
        model_config = config.get("model", {})
        data_config = config.get("data", {})
        training_config = config.get("training", {})
        
        # Initialize tokenizer and model
        model_name = model_config.get("model_name_or_path", "dbmdz/bert-base-turkish-cased")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        # Load datasets
        train_dataset = self.load_conll_data(data_config["train_file"])
        eval_dataset = self.load_conll_data(data_config["dev_file"])

        # Derive label mappings from configuration or data
        labels_from_config = model_config.get("labels")
        if labels_from_config:
            label_list = list(labels_from_config)
        else:
            label_list = []
            for sequence in train_dataset["ner_tags"]:
                for label in sequence:
                    if label not in label_list:
                        label_list.append(label)
            # Continuing from an NER checkpoint whose labels already cover the
            # data: keep its label set so the trained head is reused instead of
            # being re-initialised because one tag is missing from this data.
            checkpoint_labels = _checkpoint_labels(model_name)
            if checkpoint_labels and set(label_list) <= set(checkpoint_labels):
                label_list = checkpoint_labels

        if not label_list:
            label_list = list(self.default_labels)

        self.label2id = {label: idx for idx, label in enumerate(label_list)}
        self.id2label = {idx: label for label, idx in self.label2id.items()}
        
        # Initialize model with derived labels. When starting from a checkpoint
        # that already has a token-classification head (e.g. a previous
        # ottoman-ner model) with a different label count, re-initialise the
        # head instead of failing on the shape mismatch.
        self.model = AutoModelForTokenClassification.from_pretrained(
            model_name,
            num_labels=len(self.label2id),
            id2label=self.id2label,
            label2id=self.label2id,
            ignore_mismatched_sizes=True,
        )
        
        # Tokenize datasets
        train_dataset = train_dataset.map(self.tokenize_and_align_labels, batched=True)
        eval_dataset = eval_dataset.map(self.tokenize_and_align_labels, batched=True)
        
        # Training arguments
        training_args = TrainingArguments(
            output_dir=training_config.get("output_dir", "models/ottoman-ner"),
            num_train_epochs=training_config.get("num_train_epochs", 3),
            per_device_train_batch_size=training_config.get("per_device_train_batch_size", 4),
            per_device_eval_batch_size=training_config.get("per_device_eval_batch_size", 8),
            learning_rate=training_config.get("learning_rate", 2e-5),
            weight_decay=training_config.get("weight_decay", 0.01),
            **_warmup_kwargs(training_config),
            logging_steps=training_config.get("logging_steps", 50),
            eval_steps=training_config.get("eval_steps", 100),
            save_steps=training_config.get("save_steps", 100),
            **{_EVAL_STRATEGY_ARG: training_config.get(
                "eval_strategy", training_config.get("evaluation_strategy", "steps")
            )},
            save_strategy=training_config.get("save_strategy", "steps"),
            load_best_model_at_end=training_config.get("load_best_model_at_end", True),
            metric_for_best_model=training_config.get("metric_for_best_model", "eval_f1"),
            greater_is_better=training_config.get("greater_is_better", True),
            save_total_limit=training_config.get("save_total_limit", 3),
            report_to=training_config.get("report_to", ["tensorboard"]),
            push_to_hub=False,
        )
        
        # Data collator
        data_collator = DataCollatorForTokenClassification(self.tokenizer)
        
        # Trainer
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            data_collator=data_collator,
            compute_metrics=self.compute_metrics,
            **{_TOKENIZER_ARG: self.tokenizer},
        )
        
        # Train
        trainer.train()
        
        # Save model
        trainer.save_model()
        self.tokenizer.save_pretrained(training_args.output_dir)
        
        # Save label mappings
        output_dir = Path(training_args.output_dir)
        with open(output_dir / "label_mappings.json", 'w', encoding='utf-8') as f:
            json.dump({
                'id2label': self.id2label,
                'label2id': self.label2id
            }, f, ensure_ascii=False, indent=2)
        
        # Get final evaluation results
        eval_results = trainer.evaluate()
        
        logger.info("✅ Training completed!")
        return eval_results
    
    def evaluate(self, model_path: str, test_file: str, output_dir: Optional[str] = None) -> Dict[str, float]:
        """Evaluate a trained model."""
        logger.info("📊 Starting evaluation...")
        
        # Load model
        self.load_model(model_path)
        
        # Load test data
        test_dataset = self.load_conll_data(test_file)
        
        # Make predictions
        all_predictions = []
        all_labels = []
        
        for example in test_dataset:
            tokens = example['tokens']
            true_labels = example['ner_tags']
            
            # Get predictions
            entities = self.predict(' '.join(tokens))
            
            # Convert back to BIO format
            predicted_labels = ['O'] * len(tokens)
            for entity in entities:
                start_idx = entity['start']
                end_idx = entity['end']
                label = entity['label']
                
                if start_idx < len(predicted_labels):
                    predicted_labels[start_idx] = f"B-{label}"
                    for i in range(start_idx + 1, min(end_idx, len(predicted_labels))):
                        predicted_labels[i] = f"I-{label}"
            
            all_predictions.append(predicted_labels)
            all_labels.append(true_labels)
        
        # Calculate metrics
        results = {
            'overall_precision': precision_score(all_labels, all_predictions),
            'overall_recall': recall_score(all_labels, all_predictions),
            'overall_f1': f1_score(all_labels, all_predictions)
        }
        
        # Save results if output directory specified
        if output_dir:
            output_path = Path(output_dir)
            output_path.mkdir(parents=True, exist_ok=True)
            
            with open(output_path / "evaluation_results.json", 'w', encoding='utf-8') as f:
                json.dump(results, f, ensure_ascii=False, indent=2, default=_json_default)
            
            # Save detailed report
            report = classification_report(all_labels, all_predictions, output_dict=True)
            with open(output_path / "detailed_report.json", 'w', encoding='utf-8') as f:
                json.dump(report, f, ensure_ascii=False, indent=2, default=_json_default)
        
        logger.info("✅ Evaluation completed!")
        return results
