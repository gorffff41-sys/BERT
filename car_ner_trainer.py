#!/usr/bin/env python3
"""
Скрипт обучения специализированной автомобильной NER модели
"""

import os
import json
import torch
import numpy as np
from typing import List, Dict, Any, Tuple
from dataclasses import dataclass
from transformers import (
    AutoTokenizer, 
    AutoModelForTokenClassification,
    TrainingArguments, 
    Trainer,
    DataCollatorForTokenClassification
)
from datasets import Dataset
from seqeval.metrics import f1_score, precision_score, recall_score, classification_report
import warnings
warnings.filterwarnings("ignore")

# Отключаем TensorFlow для совместимости
os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["USE_TF"] = "0"

@dataclass
class TrainingConfig:
    model_name: str = "sberbank-ai/ruBert-base"
    output_dir: str = "./car-ner-model"
    train_file: str = "car_ner_train.json"
    val_file: str = "car_ner_val.json"
    test_file: str = "car_ner_test.json"
    max_length: int = 256
    batch_size: int = 16
    learning_rate: float = 2e-5
    num_epochs: int = 5
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01
    seed: int = 42

class CarTokenizer:
    """Кастомная токенизация для автомобильных терминов"""
    
    def __init__(self, model_name: str):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.add_special_tokens()
        
    def add_special_tokens(self):
        """Добавление специальных токенов для автомобильной тематики"""
        car_special_tokens = {
            'additional_special_tokens': [
                # Популярные бренды
                'BMW', 'Mercedes', 'Audi', 'Toyota', 'Honda', 'Volkswagen', 
                'Ford', 'Chevrolet', 'Nissan', 'Hyundai', 'Kia', 'Mazda',
                'Subaru', 'Lexus', 'Infiniti', 'Acura', 'Porsche', 'Jaguar',
                'Land Rover', 'Volvo', 'Saab', 'Mitsubishi', 'Suzuki',
                'Renault', 'Peugeot', 'Citroen', 'Fiat', 'Alfa Romeo',
                'Seat', 'Skoda', 'Opel', 'Lada', 'UAZ', 'Tesla', 'Genesis',
                
                # Популярные модели
                'X5', 'X3', 'X1', 'Camry', 'Civic', 'A4', 'A6', 'Golf', 
                'Focus', 'Cruze', 'Altima', 'Elantra', 'Optima', 'CX-5',
                'Outback', 'IS', 'Q50', 'TLX', '911', 'F-Pace', 'Discovery',
                'XC90', '9-3', 'Outlander', 'Swift', 'Megane', '308',
                'C4', '500', 'Giulietta', 'Ibiza', 'Octavia', 'Astra',
                'Vesta', 'Patriot', 'Model 3', 'G70',
                
                # Автомобильные термины
                'пробег', 'кпп', 'привод', 'литров', 'гибрид', 'автомат',
                'механика', 'робот', 'вариатор', 'бензин', 'дизель',
                'электрический', 'полный', 'передний', 'задний', 'седан',
                'хэтчбек', 'универсал', 'внедорожник', 'кроссовер', 'купе',
                'кабриолет', 'пикап', 'минивэн', 'фургон', 'красный',
                'синий', 'белый', 'черный', 'серый', 'зеленый', 'желтый'
            ]
        }
        
        # Добавляем специальные токены
        self.tokenizer.add_special_tokens(car_special_tokens)
        
    def tokenize_with_entities(self, text: str, entities: List[Dict[str, Any]]) -> Tuple[List[str], List[str]]:
        """Токенизация с учетом границ сущностей"""
        # Сортируем сущности по начальной позиции
        entities.sort(key=lambda x: x['start'])
        
        tokens = []
        labels = []
        
        current_pos = 0
        for entity in entities:
            # Текст до сущности
            if current_pos < entity['start']:
                pre_text = text[current_pos:entity['start']]
                pre_tokens = self.tokenizer.tokenize(pre_text)
                tokens.extend(pre_tokens)
                labels.extend(['O'] * len(pre_tokens))
            
            # Текст сущности
            entity_text = text[entity['start']:entity['end']]
            entity_tokens = self.tokenizer.tokenize(entity_text)
            tokens.extend(entity_tokens)
            
            # Разметка сущности
            if len(entity_tokens) == 1:
                labels.append(f'B-{entity["label"]}')
            else:
                labels.append(f'B-{entity["label"]}')
                labels.extend([f'I-{entity["label"]}'] * (len(entity_tokens) - 1))
            
            current_pos = entity['end']
        
        # Текст после последней сущности
        if current_pos < len(text):
            post_text = text[current_pos:]
            post_tokens = self.tokenizer.tokenize(post_text)
            tokens.extend(post_tokens)
            labels.extend(['O'] * len(post_tokens))
        
        return tokens, labels

class CarNERDataset:
    """Класс для работы с датасетом автомобильной NER"""
    
    def __init__(self, tokenizer: CarTokenizer, max_length: int = 256):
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
            
    def align_labels_with_tokens(self, labels: List[str], word_ids: List[int]) -> List[int]:
        """Выравнивание меток с токенами"""
        aligned_labels = []
        previous_word_idx = None
        
        for word_idx in word_ids:
            if word_idx is None:
                # Специальные токены ([CLS], [SEP], [PAD])
                aligned_labels.append(-100)
            elif word_idx != previous_word_idx:
                # Новое слово
                label_id = self.label2id.get(labels[word_idx], self.label2id['O'])
                aligned_labels.append(label_id)
            else:
                # Подтокен того же слова
                aligned_labels.append(-100)
            
            previous_word_idx = word_idx
            
        return aligned_labels
        
    def tokenize_examples(self, examples: Dict[str, List]) -> Dict[str, List]:
        """Токенизация примеров"""
        tokenized = {
            'input_ids': [],
            'attention_mask': [],
            'labels': []
        }
        
        for i in range(len(examples['text'])):
            text = examples['text'][i]
            entities = examples['entities'][i]
            
            # Токенизация с сущностями
            tokens, labels = self.tokenizer.tokenize_with_entities(text, entities)
            
            # Преобразование в input_ids
            input_ids = self.tokenizer.tokenizer.convert_tokens_to_ids(tokens)
            
            # Обрезка до максимальной длины
            if len(input_ids) > self.max_length - 2:  # -2 для [CLS] и [SEP]
                input_ids = input_ids[:self.max_length - 2]
                labels = labels[:self.max_length - 2]
            
            # Добавление специальных токенов
            input_ids = [self.tokenizer.tokenizer.cls_token_id] + input_ids + [self.tokenizer.tokenizer.sep_token_id]
            labels = ['O'] + labels + ['O']  # [CLS] и [SEP] получают метку O
            
            # Padding
            attention_mask = [1] * len(input_ids)
            padding_length = self.max_length - len(input_ids)
            
            if padding_length > 0:
                input_ids.extend([self.tokenizer.tokenizer.pad_token_id] * padding_length)
                attention_mask.extend([0] * padding_length)
                labels.extend(['O'] * padding_length)
            
            # Преобразование меток в ID
            label_ids = [self.label2id.get(label, self.label2id['O']) for label in labels]
            
            tokenized['input_ids'].append(input_ids)
            tokenized['attention_mask'].append(attention_mask)
            tokenized['labels'].append(label_ids)
            
        return tokenized
        
    def create_dataset(self, data: List[Dict[str, Any]]) -> Dataset:
        """Создание датасета для обучения"""
        # Подготовка данных
        texts = [item['text'] for item in data]
        entities = [item['entities'] for item in data]
        
        # Создание датасета
        dataset_dict = {
            'text': texts,
            'entities': entities
        }
        
        dataset = Dataset.from_dict(dataset_dict)
        
        # Токенизация
        tokenized_dataset = dataset.map(
            self.tokenize_examples,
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

def train_car_ner_model(config: TrainingConfig):
    """Обучение автомобильной NER модели"""
    
    print("🚀 Обучение специализированной автомобильной NER модели")
    print("="*70)
    
    # Установка seed для воспроизводимости
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    
    # Инициализация токенизатора
    print("📝 Инициализация токенизатора...")
    tokenizer = CarTokenizer(config.model_name)
    
    # Создание датасета
    print("📊 Создание датасета...")
    dataset_handler = CarNERDataset(tokenizer, config.max_length)
    
    # Загрузка данных
    train_data = dataset_handler.load_dataset(config.train_file)
    val_data = dataset_handler.load_dataset(config.val_file)
    
    print(f"   Обучающих примеров: {len(train_data)}")
    print(f"   Валидационных примеров: {len(val_data)}")
    
    # Создание датасетов
    train_dataset = dataset_handler.create_dataset(train_data)
    val_dataset = dataset_handler.create_dataset(val_data)
    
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
    
    # Обновление размера эмбеддингов для новых токенов
    model.resize_token_embeddings(len(tokenizer.tokenizer))
    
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
        save_total_limit=3,
        logging_steps=100,
        eval_steps=500,
        seed=config.seed,
        report_to="none",  # Отключаем wandb
        fp16=False,  # Отключаем fp16 для стабильности
    )
    
    # Data collator
    data_collator = DataCollatorForTokenClassification(tokenizer.tokenizer)
    
    # Тренер
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=tokenizer.tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )
    
    # Обучение
    print("🎯 Начало обучения...")
    trainer.train()
    
    # Сохранение модели
    print("💾 Сохранение модели...")
    trainer.save_model()
    tokenizer.tokenizer.save_pretrained(config.output_dir)
    
    # Оценка на тестовом наборе
    if os.path.exists(config.test_file):
        print("📈 Оценка на тестовом наборе...")
        test_data = dataset_handler.load_dataset(config.test_file)
        test_dataset = dataset_handler.create_dataset(test_data)
        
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
        trainer, dataset_handler = train_car_ner_model(config)
        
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
