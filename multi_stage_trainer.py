#!/usr/bin/env python3
"""
Многоэтапное дообучение Car NER модели
Исправляет проблемы переобучения и улучшает обобщение
"""

import os
import json
import torch
import numpy as np
from typing import List, Dict, Any, Tuple
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer, AutoModelForTokenClassification, 
    TrainingArguments, Trainer, DataCollatorForTokenClassification
)
from sklearn.metrics import precision_recall_fscore_support
import warnings
warnings.filterwarnings("ignore")

# Отключаем TensorFlow
os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["USE_TF"] = "0"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

class CarNERDataset(Dataset):
    """Датасет для Car NER"""
    
    def __init__(self, data: List[Dict], tokenizer, max_length: int = 512):
        self.data = data
        self.tokenizer = tokenizer
        self.max_length = max_length
        
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        text = item['text']
        entities = item['entities']
        
        # Токенизация
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        # Создание меток
        labels = self.create_labels(text, entities, encoding)
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(labels, dtype=torch.long)
        }
    
    def create_labels(self, text: str, entities: List[Dict], encoding) -> List[int]:
        """Создание меток для токенов"""
        # Инициализация меток
        labels = [-100] * self.max_length
        
        # Маппинг позиций символов к токенам
        char_to_token = {}
        for token_idx, token in enumerate(encoding.tokens()):
            if token.startswith('##'):
                continue
            token_start = encoding.token_to_chars(token_idx)[0]
            char_to_token[token_start] = token_idx
        
        # Разметка сущностей
        for entity in entities:
            start_char = entity['start']
            end_char = entity['end']
            label = entity['label']
            
            # Поиск соответствующих токенов
            start_token = None
            end_token = None
            
            for char_pos, token_idx in char_to_token.items():
                if char_pos <= start_char < char_pos + len(encoding.tokens()[token_idx]):
                    start_token = token_idx
                if char_pos < end_char <= char_pos + len(encoding.tokens()[token_idx]):
                    end_token = token_idx
            
            if start_token is not None and end_token is not None:
                # Разметка токенов
                labels[start_token] = self.tokenizer.convert_tokens_to_ids(f"B-{label}")
                for i in range(start_token + 1, end_token + 1):
                    if i < len(labels):
                        labels[i] = self.tokenizer.convert_tokens_to_ids(f"I-{label}")
        
        return labels

class MultiStageTrainer:
    """Многоэтапный тренер для дообучения модели"""
    
    def __init__(self, model_path: str = "./fine-tuned-model"):
        self.model_path = model_path
        self.setup_tokenizer()
        self.setup_model()
        
    def setup_tokenizer(self):
        """Настройка токенизатора"""
        print("📥 Загрузка токенизатора...")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        
        # Добавление автомобильных терминов
        automotive_terms = [
            'BMW', 'Mercedes', 'Audi', 'Toyota', 'Volkswagen', 'Honda',
            'Ford', 'Lexus', 'Tesla', 'Nissan', 'Hyundai', 'Kia', 'Skoda',
            'X5', 'X6', 'X3', 'Camry', 'Civic', 'A4', 'A6', 'Q5', 'Q7',
            'Golf', 'Passat', 'Focus', 'RAV4', 'CR-V', 'RX', 'Model3',
            'бмв', 'ауди', 'тойота', 'хонда', 'форд', 'лексус', 'тесла',
            'х5', 'х6', 'х3', 'камри', 'сивик', 'а4', 'а6', 'к5', 'к7'
        ]
        
        self.tokenizer.add_tokens(automotive_terms)
        print(f"✅ Токенизатор настроен, словарь: {len(self.tokenizer)} токенов")
        
    def setup_model(self):
        """Настройка модели"""
        print("📥 Загрузка модели...")
        self.model = AutoModelForTokenClassification.from_pretrained(self.model_path)
        
        # Изменение размера эмбеддингов
        self.model.resize_token_embeddings(len(self.tokenizer))
        print("✅ Модель настроена")
        
    def load_datasets(self, train_path: str, val_path: str, test_path: str):
        """Загрузка датасетов"""
        print("📥 Загрузка датасетов...")
        
        with open(train_path, 'r', encoding='utf-8') as f:
            train_data = json.load(f)
        with open(val_path, 'r', encoding='utf-8') as f:
            val_data = json.load(f)
        with open(test_path, 'r', encoding='utf-8') as f:
            test_data = json.load(f)
        
        self.train_dataset = CarNERDataset(train_data, self.tokenizer)
        self.val_dataset = CarNERDataset(val_data, self.tokenizer)
        self.test_dataset = CarNERDataset(test_data, self.tokenizer)
        
        print(f"✅ Датасеты загружены:")
        print(f"   Train: {len(self.train_dataset)} примеров")
        print(f"   Val: {len(self.val_dataset)} примеров")
        print(f"   Test: {len(self.test_dataset)} примеров")
        
    def stage1_basic_training(self):
        """Этап 1: Базовое дообучение на простых примерах"""
        print("\n🚀 ЭТАП 1: БАЗОВОЕ ДООБУЧЕНИЕ")
        print("=" * 50)
        
        # Аргументы обучения для этапа 1
        training_args = TrainingArguments(
            output_dir="./stage1-model",
            learning_rate=5e-5,  # Высокий learning rate для быстрого обучения
            per_device_train_batch_size=8,
            per_device_eval_batch_size=8,
            num_train_epochs=3,  # Мало эпох для базового обучения
            weight_decay=0.01,
            warmup_ratio=0.1,
            logging_steps=50,
            evaluation_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="f1",
            greater_is_better=True,
            save_total_limit=2,
            remove_unused_columns=False
        )
        
        # Тренер
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=self.train_dataset,
            eval_dataset=self.val_dataset,
            tokenizer=self.tokenizer,
            data_collator=DataCollatorForTokenClassification(tokenizer=self.tokenizer),
            compute_metrics=self.compute_metrics
        )
        
        # Обучение
        print("📚 Начало базового дообучения...")
        trainer.train()
        
        # Сохранение модели этапа 1
        trainer.save_model("./stage1-model")
        print("✅ Этап 1 завершен, модель сохранена в ./stage1-model")
        
        return trainer
    
    def stage2_complex_training(self):
        """Этап 2: Дообучение на сложных случаях"""
        print("\n🚀 ЭТАП 2: ДООБУЧЕНИЕ НА СЛОЖНЫХ СЛУЧАЯХ")
        print("=" * 50)
        
        # Загрузка модели этапа 1
        self.model = AutoModelForTokenClassification.from_pretrained("./stage1-model")
        
        # Аргументы обучения для этапа 2
        training_args = TrainingArguments(
            output_dir="./stage2-model",
            learning_rate=3e-5,  # Средний learning rate
            per_device_train_batch_size=6,  # Меньший batch size для сложных случаев
            per_device_eval_batch_size=6,
            num_train_epochs=5,  # Больше эпох для сложных случаев
            weight_decay=0.01,
            warmup_ratio=0.1,
            logging_steps=50,
            evaluation_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="f1",
            greater_is_better=True,
            save_total_limit=2,
            remove_unused_columns=False
        )
        
        # Тренер
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=self.train_dataset,
            eval_dataset=self.val_dataset,
            tokenizer=self.tokenizer,
            data_collator=DataCollatorForTokenClassification(tokenizer=self.tokenizer),
            compute_metrics=self.compute_metrics
        )
        
        # Обучение
        print("📚 Начало дообучения на сложных случаях...")
        trainer.train()
        
        # Сохранение модели этапа 2
        trainer.save_model("./stage2-model")
        print("✅ Этап 2 завершен, модель сохранена в ./stage2-model")
        
        return trainer
    
    def stage3_fine_tuning(self):
        """Этап 3: Тонкая настройка на проблемных случаях"""
        print("\n🚀 ЭТАП 3: ТОНКАЯ НАСТРОЙКА")
        print("=" * 50)
        
        # Загрузка модели этапа 2
        self.model = AutoModelForTokenClassification.from_pretrained("./stage2-model")
        
        # Аргументы обучения для этапа 3
        training_args = TrainingArguments(
            output_dir="./stage3-model",
            learning_rate=1e-5,  # Низкий learning rate для тонкой настройки
            per_device_train_batch_size=4,  # Очень маленький batch size
            per_device_eval_batch_size=4,
            num_train_epochs=7,  # Много эпох для тонкой настройки
            weight_decay=0.01,
            warmup_ratio=0.1,
            logging_steps=50,
            evaluation_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="f1",
            greater_is_better=True,
            save_total_limit=2,
            remove_unused_columns=False
        )
        
        # Тренер
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=self.train_dataset,
            eval_dataset=self.val_dataset,
            tokenizer=self.tokenizer,
            data_collator=DataCollatorForTokenClassification(tokenizer=self.tokenizer),
            compute_metrics=self.compute_metrics
        )
        
        # Обучение
        print("📚 Начало тонкой настройки...")
        trainer.train()
        
        # Сохранение финальной модели
        trainer.save_model("./final-improved-model")
        print("✅ Этап 3 завершен, финальная модель сохранена в ./final-improved-model")
        
        return trainer
    
    def compute_metrics(self, eval_pred):
        """Вычисление метрик"""
        predictions, labels = eval_pred
        predictions = np.argmax(predictions, axis=2)
        
        # Удаление padding токенов
        true_predictions = [
            [self.model.config.id2label[p] for (p, l) in zip(prediction, label) if l != -100]
            for prediction, label in zip(predictions, labels)
        ]
        true_labels = [
            [self.model.config.id2label[l] for (p, l) in zip(prediction, label) if l != -100]
            for prediction, label in zip(predictions, labels)
        ]
        
        # Вычисление метрик
        precision, recall, f1, _ = precision_recall_fscore_support(
            true_labels, true_predictions, average='weighted'
        )
        
        return {
            'precision': precision,
            'recall': recall,
            'f1': f1
        }
    
    def run_multi_stage_training(self):
        """Запуск многоэтапного обучения"""
        print("🚀 ЗАПУСК МНОГОЭТАПНОГО ДООБУЧЕНИЯ")
        print("=" * 60)
        
        # Загрузка датасетов
        self.load_datasets("robust_train.json", "robust_val.json", "robust_test.json")
        
        # Этап 1: Базовое дообучение
        stage1_trainer = self.stage1_basic_training()
        
        # Этап 2: Дообучение на сложных случаях
        stage2_trainer = self.stage2_complex_training()
        
        # Этап 3: Тонкая настройка
        stage3_trainer = self.stage3_fine_tuning()
        
        # Финальная оценка
        print("\n📊 ФИНАЛЬНАЯ ОЦЕНКА")
        print("=" * 30)
        
        final_metrics = stage3_trainer.evaluate(self.test_dataset)
        print(f"📈 Финальные метрики на тестовом наборе:")
        print(f"   Precision: {final_metrics['eval_precision']:.4f}")
        print(f"   Recall: {final_metrics['eval_recall']:.4f}")
        print(f"   F1-score: {final_metrics['eval_f1']:.4f}")
        
        print(f"\n✅ МНОГОЭТАПНОЕ ДООБУЧЕНИЕ ЗАВЕРШЕНО!")
        print("=" * 60)
        
        return stage3_trainer

def main():
    """Основная функция"""
    # Инициализация многоэтапного тренера
    trainer = MultiStageTrainer("./fine-tuned-model")
    
    # Запуск многоэтапного обучения
    final_trainer = trainer.run_multi_stage_training()
    
    print("\n🎉 МОДЕЛЬ УСПЕШНО ДООБУЧЕНА!")
    print("📁 Финальная модель сохранена в: ./final-improved-model")

if __name__ == "__main__":
    main()
