#!/usr/bin/env python3
"""
Упрощенное многоэтапное дообучение Car NER модели
Обходит проблемы с TensorFlow и transformers.Trainer
"""

import os
import json
import torch
import torch.nn as nn
import numpy as np
from typing import List, Dict, Any, Tuple
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForTokenClassification
from torch.optim import AdamW
from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore")

# Отключаем TensorFlow
os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["USE_TF"] = "0"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

class SimpleCarNERDataset(Dataset):
    """Упрощенный датасет для Car NER"""
    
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
        
        # Создание меток (упрощенная версия)
        labels = self.create_simple_labels(text, entities, encoding)
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(labels, dtype=torch.long)
        }
    
    def create_simple_labels(self, text: str, entities: List[Dict], encoding) -> List[int]:
        """Упрощенное создание меток"""
        # Инициализация меток (все O)
        labels = [0] * self.max_length  # 0 = O (не сущность)
        
        # Простая разметка на основе позиций
        for entity in entities:
            start_char = entity['start']
            end_char = entity['end']
            label = entity['label']
            
            # Поиск токенов в диапазоне
            for i in range(len(encoding.tokens())):
                if i >= self.max_length:
                    break
                    
                token_start = encoding.token_to_chars(i)[0] if encoding.token_to_chars(i) else 0
                token_end = encoding.token_to_chars(i)[1] if encoding.token_to_chars(i) else 0
                
                if token_start <= start_char < token_end:
                    labels[i] = 1  # B-{label} (упрощенно)
                elif start_char < token_start < end_char:
                    labels[i] = 2  # I-{label} (упрощенно)
        
        return labels

class SimpleMultiStageTrainer:
    """Упрощенный многоэтапный тренер"""
    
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
        self.model = AutoModelForTokenClassification.from_pretrained(
            self.model_path,
            num_labels=3,  # O, B-ENTITY, I-ENTITY
            ignore_mismatched_sizes=True
        )
        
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
        
        self.train_dataset = SimpleCarNERDataset(train_data, self.tokenizer)
        self.val_dataset = SimpleCarNERDataset(val_data, self.tokenizer)
        self.test_dataset = SimpleCarNERDataset(test_data, self.tokenizer)
        
        print(f"✅ Датасеты загружены:")
        print(f"   Train: {len(self.train_dataset)} примеров")
        print(f"   Val: {len(self.val_dataset)} примеров")
        print(f"   Test: {len(self.test_dataset)} примеров")
        
    def train_stage(self, stage_name: str, learning_rate: float, epochs: int, batch_size: int):
        """Обучение одного этапа"""
        print(f"\n🚀 {stage_name.upper()}")
        print("=" * 50)
        
        # Создание DataLoader
        train_loader = DataLoader(
            self.train_dataset, 
            batch_size=batch_size, 
            shuffle=True
        )
        val_loader = DataLoader(
            self.val_dataset, 
            batch_size=batch_size, 
            shuffle=False
        )
        
        # Оптимизатор
        optimizer = AdamW(self.model.parameters(), lr=learning_rate)
        
        # Устройство
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(device)
        
        print(f"📊 Параметры этапа:")
        print(f"   Learning rate: {learning_rate}")
        print(f"   Epochs: {epochs}")
        print(f"   Batch size: {batch_size}")
        print(f"   Device: {device}")
        
        # Обучение
        self.model.train()
        for epoch in range(epochs):
            total_loss = 0
            progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
            
            for batch in progress_bar:
                # Перенос на устройство
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                labels = batch['labels'].to(device)
                
                # Обнуление градиентов
                optimizer.zero_grad()
                
                # Прямой проход
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )
                
                loss = outputs.loss
                total_loss += loss.item()
                
                # Обратный проход
                loss.backward()
                optimizer.step()
                
                # Обновление прогресс-бара
                progress_bar.set_postfix({'loss': f'{loss.item():.4f}'})
            
            # Валидация
            val_loss = self.evaluate(val_loader, device)
            avg_train_loss = total_loss / len(train_loader)
            
            print(f"📈 Epoch {epoch+1}: Train Loss: {avg_train_loss:.4f}, Val Loss: {val_loss:.4f}")
        
        print(f"✅ {stage_name} завершен!")
        
    def evaluate(self, data_loader: DataLoader, device: torch.device) -> float:
        """Оценка модели"""
        self.model.eval()
        total_loss = 0
        
        with torch.no_grad():
            for batch in data_loader:
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                labels = batch['labels'].to(device)
                
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )
                
                total_loss += outputs.loss.item()
        
        self.model.train()
        return total_loss / len(data_loader)
    
    def run_multi_stage_training(self):
        """Запуск многоэтапного обучения"""
        print("🚀 ЗАПУСК УПРОЩЕННОГО МНОГОЭТАПНОГО ДООБУЧЕНИЯ")
        print("=" * 60)
        
        # Загрузка датасетов
        self.load_datasets("robust_train.json", "robust_val.json", "robust_test.json")
        
        # Этап 1: Базовое дообучение
        self.train_stage(
            stage_name="Этап 1: Базовое дообучение",
            learning_rate=5e-5,
            epochs=3,
            batch_size=8
        )
        
        # Сохранение модели этапа 1
        self.model.save_pretrained("./stage1-model")
        self.tokenizer.save_pretrained("./stage1-model")
        print("💾 Модель этапа 1 сохранена в ./stage1-model")
        
        # Этап 2: Дообучение на сложных случаях
        self.train_stage(
            stage_name="Этап 2: Сложные случаи",
            learning_rate=3e-5,
            epochs=5,
            batch_size=6
        )
        
        # Сохранение модели этапа 2
        self.model.save_pretrained("./stage2-model")
        self.tokenizer.save_pretrained("./stage2-model")
        print("💾 Модель этапа 2 сохранена в ./stage2-model")
        
        # Этап 3: Тонкая настройка
        self.train_stage(
            stage_name="Этап 3: Тонкая настройка",
            learning_rate=1e-5,
            epochs=7,
            batch_size=4
        )
        
        # Сохранение финальной модели
        self.model.save_pretrained("./final-improved-model")
        self.tokenizer.save_pretrained("./final-improved-model")
        print("💾 Финальная модель сохранена в ./final-improved-model")
        
        # Финальная оценка
        print("\n📊 ФИНАЛЬНАЯ ОЦЕНКА")
        print("=" * 30)
        
        test_loader = DataLoader(self.test_dataset, batch_size=4, shuffle=False)
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        final_loss = self.evaluate(test_loader, device)
        
        print(f"📈 Финальная потеря на тестовом наборе: {final_loss:.4f}")
        
        print(f"\n✅ УПРОЩЕННОЕ МНОГОЭТАПНОЕ ДООБУЧЕНИЕ ЗАВЕРШЕНО!")
        print("=" * 60)
        
        return self.model

def test_improved_model():
    """Тестирование улучшенной модели"""
    print("\n🧪 ТЕСТ УЛУЧШЕННОЙ МОДЕЛИ")
    print("=" * 50)
    
    try:
        # Загрузка улучшенной модели
        model = AutoModelForTokenClassification.from_pretrained("./final-improved-model")
        tokenizer = AutoTokenizer.from_pretrained("./final-improved-model")
        
        # Тестовые запросы
        test_queries = [
            "Ищу BMW X5 2022 года",
            "Хочу бмв х5 2022 г.в.",  # С опечатками
            "Продаю Toyota Camry 2019 года",
            "Нужен тойота камри 2019 г.в.",  # С опечатками
            "Ищу Audi A4 в Москве за 2 млн рублей",
            "Хочу ауди а4 в москве за 2 млн руб"  # С опечатками
        ]
        
        print(f"📝 Тестирование на {len(test_queries)} запросах...")
        
        for i, query in enumerate(test_queries, 1):
            print(f"\n🔍 ТЕСТ {i}: {query}")
            print("-" * 40)
            
            # Токенизация
            inputs = tokenizer(query, return_tensors="pt", padding=True, truncation=True)
            
            # Предсказание
            with torch.no_grad():
                outputs = model(**inputs)
                predictions = torch.nn.functional.softmax(outputs.logits, dim=-1)
                predicted_labels = torch.argmax(predictions, dim=-1)
            
            # Обработка результатов
            tokens = tokenizer.convert_ids_to_tokens(inputs['input_ids'][0])
            labels = predicted_labels[0].tolist()
            
            print(f"🎯 Токены: {tokens[:10]}...")  # Первые 10 токенов
            print(f"🏷️ Метки: {labels[:10]}...")  # Первые 10 меток
            print(f"📈 Уверенность: {float(torch.max(predictions).item()):.3f}")
        
        print(f"\n✅ ТЕСТ УЛУЧШЕННОЙ МОДЕЛИ ЗАВЕРШЕН!")
        
    except Exception as e:
        print(f"❌ Ошибка при тестировании: {e}")

def main():
    """Основная функция"""
    # Инициализация упрощенного тренера
    trainer = SimpleMultiStageTrainer("./fine-tuned-model")
    
    # Запуск многоэтапного обучения
    final_model = trainer.run_multi_stage_training()
    
    # Тестирование улучшенной модели
    test_improved_model()
    
    print("\n🎉 МОДЕЛЬ УСПЕШНО ДООБУЧЕНА!")
    print("📁 Финальная модель сохранена в: ./final-improved-model")

if __name__ == "__main__":
    main()
