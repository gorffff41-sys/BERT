#!/usr/bin/env python3
"""
Упрощенный скрипт обучения автомобильной NER модели без TensorFlow
"""

import os
import json
import torch
import numpy as np
from typing import List, Dict, Any, Tuple
from dataclasses import dataclass
import warnings
warnings.filterwarnings("ignore")

# Отключаем TensorFlow полностью
os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["USE_TF"] = "0"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

from transformers import (
    AutoTokenizer, 
    AutoModelForTokenClassification,
    TrainingArguments, 
    Trainer,
    DataCollatorForTokenClassification
)
from datasets import Dataset
from seqeval.metrics import f1_score, precision_score, recall_score

@dataclass
class TrainingConfig:
    model_name: str = "sberbank-ai/ruBert-base"
    output_dir: str = "./car-ner-model"
    train_file: str = "car_ner_train.json"
    val_file: str = "car_ner_val.json"
    test_file: str = "car_ner_test.json"
    max_length: int = 256
    batch_size: int = 8  # Уменьшаем для стабильности
    learning_rate: float = 2e-5
    num_epochs: int = 3  # Уменьшаем для быстрого тестирования
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01
    seed: int = 42

class SimpleCarNERDataset:
    """Упрощенный класс для работы с датасетом"""
    
    def __init__(self, tokenizer, max_length: int = 256):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.label_list = self.get_label_list()
        self.label2id = {label: i for i, label in enumerate(self.label_list)}
        self.id2label = {i: label for i, label in enumerate(self.label_list)}
        
    def get_label_list(self) -> List[str]:
        """Получение списка всех возможных меток"""
        labels = ['O']  # Outside
        
        # Основные сущности
        entity_types = [
            'CAR_BRAND', 'CAR_MODEL', 'CAR_COLOR', 'BODY_TYPE', 
            'GEARBOX_TYPE', 'FUEL_TYPE', 'ENGINE_TYPE', 'DRIVETRAIN',
            'CAR_YEAR', 'MILEAGE', 'PRICE', 'LOCATION'
        ]
        
        for entity_type in entity_types:
            labels.append(f'B-{entity_type}')
            labels.append(f'I-{entity_type}')
            
        return labels
        
    def load_dataset(self, file_path: str) -> List[Dict[str, Any]]:
        """Загрузка датасета из файла"""
        with open(file_path, 'r', encoding='utf-8') as f:
            return json.load(f)
            
    def tokenize_and_align_labels(self, examples):
        """Токенизация и выравнивание меток"""
        tokenized_inputs = self.tokenizer(
            examples["text"],
            truncation=True,
            padding=True,
            max_length=self.max_length,
            is_split_into_words=True
        )
        
        labels = []
        for i, label in enumerate(examples["labels"]):
            word_ids = tokenized_inputs.word_ids(batch_index=i)
            previous_word_idx = None
            label_ids = []
            
            for word_idx in word_ids:
                if word_idx is None:
                    label_ids.append(-100)
                elif word_idx != previous_word_idx:
                    label_ids.append(self.label2id.get(label[word_idx], self.label2id['O']))
                else:
                    label_ids.append(-100)
                previous_word_idx = word_idx
            
            labels.append(label_ids)
        
        tokenized_inputs["labels"] = labels
        return tokenized_inputs
        
    def prepare_dataset(self, data: List[Dict[str, Any]]) -> Dataset:
        """Подготовка датасета для обучения"""
        texts = []
        labels = []
        
        for item in data:
            text = item['text']
            entities = item['entities']
            
            # Простая токенизация по словам
            words = text.split()
            word_labels = ['O'] * len(words)
            
            # Разметка сущностей
            for entity in entities:
                entity_text = entity['text']
                entity_label = entity['label']
                
                # Поиск сущности в тексте
                for i, word in enumerate(words):
                    if entity_text in word or word in entity_text:
                        if i == 0 or word_labels[i-1] == 'O':
                            word_labels[i] = f'B-{entity_label}'
                        else:
                            word_labels[i] = f'I-{entity_label}'
            
            texts.append(words)
            labels.append(word_labels)
        
        # Создание датасета
        dataset_dict = {
            'text': texts,
            'labels': labels
        }
        
        dataset = Dataset.from_dict(dataset_dict)
        
        # Токенизация
        tokenized_dataset = dataset.map(
            self.tokenize_and_align_labels,
            batched=True,
            remove_columns=dataset.column_names
        )
        
        return tokenized_dataset

def compute_metrics(p):
    """Вычисление метрик качества"""
    predictions, labels = p
    predictions = np.argmax(predictions, axis=2)
    
    # Удаляем padding и специальные токены
    true_predictions = []
    true_labels = []
    
    for prediction, label in zip(predictions, labels):
        pred_sequence = []
        label_sequence = []
        
        for p_id, l_id in zip(prediction, label):
            if l_id != -100:
                pred_sequence.append(p_id)
                label_sequence.append(l_id)
        
        if pred_sequence and label_sequence:
            true_predictions.append(pred_sequence)
            true_labels.append(label_sequence)
    
    if not true_predictions:
        return {
            "f1": 0.0,
            "precision": 0.0,
            "recall": 0.0
        }
    
    # Преобразование в строковые метки
    pred_labels = []
    true_label_names = []
    
    for pred_seq, true_seq in zip(true_predictions, true_labels):
        pred_labels.append([str(p) for p in pred_seq])
        true_label_names.append([str(t) for t in true_seq])
    
    try:
        f1 = f1_score(true_label_names, pred_labels)
        precision = precision_score(true_label_names, pred_labels)
        recall = recall_score(true_label_names, pred_labels)
        
        return {
            "f1": f1,
            "precision": precision,
            "recall": recall
        }
    except:
        return {
            "f1": 0.0,
            "precision": 0.0,
            "recall": 0.0
        }

def train_simple_car_ner_model(config: TrainingConfig):
    """Обучение упрощенной автомобильной NER модели"""
    
    print("🚀 Обучение упрощенной автомобильной NER модели")
    print("="*70)
    
    # Установка seed для воспроизводимости
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    
    # Инициализация токенизатора
    print("📝 Инициализация токенизатора...")
    tokenizer = AutoTokenizer.from_pretrained(config.model_name)
    
    # Создание датасета
    print("📊 Создание датасета...")
    dataset_handler = SimpleCarNERDataset(tokenizer, config.max_length)
    
    # Загрузка данных
    train_data = dataset_handler.load_dataset(config.train_file)
    val_data = dataset_handler.load_dataset(config.val_file)
    
    print(f"   Обучающих примеров: {len(train_data)}")
    print(f"   Валидационных примеров: {len(val_data)}")
    
    # Создание датасетов
    train_dataset = dataset_handler.prepare_dataset(train_data)
    val_dataset = dataset_handler.prepare_dataset(val_data)
    
    print(f"   Меток: {len(dataset_handler.label_list)}")
    print(f"   Типы сущностей: {len([l for l in dataset_handler.label_list if l.startswith('B-')])}")
    
    # Загрузка модели
    print("🤖 Загрузка модели...")
    model = AutoModelForTokenClassification.from_pretrained(
        config.model_name,
        num_labels=len(dataset_handler.label_list),
        id2label=dataset_handler.id2label,
        label2id=dataset_handler.label2id,
        ignore_mismatched_sizes=True
    )
    
    # Аргументы обучения
    training_args = TrainingArguments(
        output_dir=config.output_dir,
        learning_rate=config.learning_rate,
        per_device_train_batch_size=config.batch_size,
        per_device_eval_batch_size=config.batch_size,
        num_train_epochs=config.num_epochs,
        weight_decay=config.weight_decay,
        warmup_ratio=config.warmup_ratio,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        save_total_limit=2,
        logging_steps=50,
        eval_steps=200,
        seed=config.seed,
        report_to="none",
        fp16=False,
        dataloader_pin_memory=False,
    )
    
    # Data collator
    data_collator = DataCollatorForTokenClassification(tokenizer)
    
    # Тренер
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )
    
    # Обучение
    print("🎯 Начало обучения...")
    trainer.train()
    
    # Сохранение модели
    print("💾 Сохранение модели...")
    trainer.save_model()
    tokenizer.save_pretrained(config.output_dir)
    
    # Оценка на тестовом наборе
    if os.path.exists(config.test_file):
        print("📈 Оценка на тестовом наборе...")
        test_data = dataset_handler.load_dataset(config.test_file)
        test_dataset = dataset_handler.prepare_dataset(test_data)
        
        test_results = trainer.evaluate(test_dataset)
        print(f"   F1-score: {test_results['eval_f1']:.4f}")
        print(f"   Precision: {test_results['eval_precision']:.4f}")
        print(f"   Recall: {test_results['eval_recall']:.4f}")
    
    print("✅ Обучение завершено!")
    print(f"📁 Модель сохранена в: {config.output_dir}")
    
    return trainer, dataset_handler

def main():
    """Основная функция"""
    config = TrainingConfig()
    
    try:
        trainer, dataset_handler = train_simple_car_ner_model(config)
        
        print("\n🎉 Обучение успешно завершено!")
        print("="*70)
        print("📋 Следующие шаги:")
        print("   1. Протестировать модель на реальных запросах")
        print("   2. Интегрировать в основную систему")
        print("   3. Провести A/B тестирование")
        print("   4. Настроить мониторинг качества")
        
    except Exception as e:
        print(f"❌ Ошибка при обучении: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
