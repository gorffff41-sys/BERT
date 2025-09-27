#!/usr/bin/env python3
"""
Контрастивное обучение для Car NER модели
Улучшает обобщение и устойчивость к вариациям
"""

import os
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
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

class ContrastiveLoss(nn.Module):
    """Контрастивная потеря для улучшения обобщения"""
    
    def __init__(self, margin: float = 1.0, temperature: float = 0.1):
        super().__init__()
        self.margin = margin
        self.temperature = temperature
        
    def forward(self, anchor_embeddings, positive_embeddings, negative_embeddings):
        """
        Контрастивная потеря
        anchor_embeddings: эмбеддинги основного примера
        positive_embeddings: эмбеддинги положительного примера (похожего)
        negative_embeddings: эмбеддинги отрицательного примера (разного)
        """
        # Нормализация эмбеддингов
        anchor_embeddings = F.normalize(anchor_embeddings, p=2, dim=-1)
        positive_embeddings = F.normalize(positive_embeddings, p=2, dim=-1)
        negative_embeddings = F.normalize(negative_embeddings, p=2, dim=-1)
        
        # Вычисление косинусного сходства
        pos_sim = F.cosine_similarity(anchor_embeddings, positive_embeddings, dim=-1)
        neg_sim = F.cosine_similarity(anchor_embeddings, negative_embeddings, dim=-1)
        
        # Контрастивная потеря
        pos_loss = -torch.log(torch.sigmoid(pos_sim / self.temperature)).mean()
        neg_loss = -torch.log(torch.sigmoid(-neg_sim / self.temperature)).mean()
        
        return pos_loss + neg_loss

class ContrastiveCarNERDataset(Dataset):
    """Датасет с контрастивными примерами"""
    
    def __init__(self, data: List[Dict], tokenizer, max_length: int = 512):
        self.data = data
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.create_contrastive_pairs()
        
    def create_contrastive_pairs(self):
        """Создание контрастивных пар для обучения"""
        self.contrastive_pairs = []
        
        # Группировка по типам сущностей
        entity_groups = {}
        for item in self.data:
            for entity in item['entities']:
                entity_type = entity['label']
                if entity_type not in entity_groups:
                    entity_groups[entity_type] = []
                entity_groups[entity_type].append(item)
        
        # Создание пар
        for entity_type, items in entity_groups.items():
            if len(items) < 2:
                continue
                
            # Положительные пары (одинаковые типы сущностей)
            for i in range(len(items)):
                for j in range(i + 1, min(i + 3, len(items))):  # Ограничиваем количество пар
                    self.contrastive_pairs.append({
                        'anchor': items[i],
                        'positive': items[j],
                        'label': 1  # Положительная пара
                    })
            
            # Отрицательные пары (разные типы сущностей)
            other_types = [t for t in entity_groups.keys() if t != entity_type]
            for item in items[:5]:  # Ограничиваем количество
                for other_type in other_types[:2]:  # Ограничиваем количество типов
                    if other_type in entity_groups and len(entity_groups[other_type]) > 0:
                        other_item = entity_groups[other_type][0]
                        self.contrastive_pairs.append({
                            'anchor': item,
                            'positive': other_item,
                            'label': 0  # Отрицательная пара
                        })
        
        print(f"📊 Создано {len(self.contrastive_pairs)} контрастивных пар")
        
    def __len__(self):
        return len(self.contrastive_pairs)
    
    def __getitem__(self, idx):
        pair = self.contrastive_pairs[idx]
        
        # Токенизация anchor
        anchor_encoding = self.tokenizer(
            pair['anchor']['text'],
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        # Токенизация positive
        positive_encoding = self.tokenizer(
            pair['positive']['text'],
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        # Создание негативного примера (случайная перестановка)
        negative_text = self.create_negative_example(pair['anchor']['text'])
        negative_encoding = self.tokenizer(
            negative_text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        return {
            'anchor_input_ids': anchor_encoding['input_ids'].flatten(),
            'anchor_attention_mask': anchor_encoding['attention_mask'].flatten(),
            'positive_input_ids': positive_encoding['input_ids'].flatten(),
            'positive_attention_mask': positive_encoding['attention_mask'].flatten(),
            'negative_input_ids': negative_encoding['input_ids'].flatten(),
            'negative_attention_mask': negative_encoding['attention_mask'].flatten(),
            'label': torch.tensor(pair['label'], dtype=torch.long)
        }
    
    def create_negative_example(self, text: str) -> str:
        """Создание негативного примера"""
        # Простая стратегия: замена ключевых слов
        replacements = {
            'BMW': 'Toyota',
            'Toyota': 'BMW',
            'Audi': 'Mercedes',
            'Mercedes': 'Audi',
            'X5': 'Camry',
            'Camry': 'X5',
            '2022': '2019',
            '2019': '2022',
            'красный': 'синий',
            'синий': 'красный',
            'автомат': 'механика',
            'механика': 'автомат'
        }
        
        negative_text = text
        for old, new in replacements.items():
            if old in negative_text:
                negative_text = negative_text.replace(old, new)
                break
        
        return negative_text

class ContrastiveCarNERModel(nn.Module):
    """Модель с контрастивным обучением"""
    
    def __init__(self, base_model, num_labels: int = 3):
        super().__init__()
        self.base_model = base_model
        self.num_labels = num_labels
        
        # Замораживаем базовую модель
        for param in self.base_model.parameters():
            param.requires_grad = False
        
        # Добавляем слои для контрастивного обучения
        self.embedding_dim = 768  # Размер эмбеддингов BERT
        self.contrastive_dim = 256  # Размер контрастивных эмбеддингов
        
        # Проекционные слои
        self.anchor_projector = nn.Sequential(
            nn.Linear(self.embedding_dim, 512),
            nn.ReLU(),
            nn.Linear(512, self.contrastive_dim)
        )
        
        self.positive_projector = nn.Sequential(
            nn.Linear(self.embedding_dim, 512),
            nn.ReLU(),
            nn.Linear(512, self.contrastive_dim)
        )
        
        self.negative_projector = nn.Sequential(
            nn.Linear(self.embedding_dim, 512),
            nn.ReLU(),
            nn.Linear(512, self.contrastive_dim)
        )
        
        # Классификатор для основной задачи
        self.classifier = nn.Linear(self.embedding_dim, self.num_labels)
        
    def forward(self, anchor_input_ids, anchor_attention_mask,
                positive_input_ids, positive_attention_mask,
                negative_input_ids, negative_attention_mask):
        """Прямой проход с контрастивным обучением"""
        
        # Получение эмбеддингов от базовой модели
        anchor_outputs = self.base_model(
            input_ids=anchor_input_ids,
            attention_mask=anchor_attention_mask,
            output_hidden_states=True
        )
        anchor_embeddings = anchor_outputs.hidden_states[-1].mean(dim=1)  # [batch_size, 768]
        
        positive_outputs = self.base_model(
            input_ids=positive_input_ids,
            attention_mask=positive_attention_mask,
            output_hidden_states=True
        )
        positive_embeddings = positive_outputs.hidden_states[-1].mean(dim=1)
        
        negative_outputs = self.base_model(
            input_ids=negative_input_ids,
            attention_mask=negative_attention_mask,
            output_hidden_states=True
        )
        negative_embeddings = negative_outputs.hidden_states[-1].mean(dim=1)
        
        # Проекция в контрастивное пространство
        anchor_proj = self.anchor_projector(anchor_embeddings)
        positive_proj = self.positive_projector(positive_embeddings)
        negative_proj = self.negative_projector(negative_embeddings)
        
        # Классификация для основной задачи
        anchor_logits = self.classifier(anchor_embeddings)
        
        return {
            'anchor_embeddings': anchor_proj,
            'positive_embeddings': positive_proj,
            'negative_embeddings': negative_proj,
            'anchor_logits': anchor_logits
        }

class ContrastiveTrainer:
    """Тренер с контрастивным обучением"""
    
    def __init__(self, model_path: str = "./final-improved-model"):
        self.model_path = model_path
        self.setup_tokenizer()
        self.setup_model()
        
    def setup_tokenizer(self):
        """Настройка токенизатора"""
        print("📥 Загрузка токенизатора...")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        print(f"✅ Токенизатор загружен, словарь: {len(self.tokenizer)} токенов")
        
    def setup_model(self):
        """Настройка модели"""
        print("📥 Загрузка базовой модели...")
        base_model = AutoModelForTokenClassification.from_pretrained(self.model_path)
        
        # Создание контрастивной модели
        self.model = ContrastiveCarNERModel(base_model)
        print("✅ Контрастивная модель создана")
        
    def load_datasets(self, train_path: str, val_path: str):
        """Загрузка датасетов"""
        print("📥 Загрузка датасетов...")
        
        with open(train_path, 'r', encoding='utf-8') as f:
            train_data = json.load(f)
        with open(val_path, 'r', encoding='utf-8') as f:
            val_data = json.load(f)
        
        self.train_dataset = ContrastiveCarNERDataset(train_data, self.tokenizer)
        self.val_dataset = ContrastiveCarNERDataset(val_data, self.tokenizer)
        
        print(f"✅ Датасеты загружены:")
        print(f"   Train: {len(self.train_dataset)} пар")
        print(f"   Val: {len(self.val_dataset)} пар")
        
    def train_contrastive(self, epochs: int = 5, batch_size: int = 4, learning_rate: float = 1e-4):
        """Контрастивное обучение"""
        print(f"\n🚀 КОНТРАСТИВНОЕ ОБУЧЕНИЕ")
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
        
        # Контрастивная потеря
        contrastive_loss = ContrastiveLoss(margin=1.0, temperature=0.1)
        
        # Устройство
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(device)
        
        print(f"📊 Параметры обучения:")
        print(f"   Epochs: {epochs}")
        print(f"   Batch size: {batch_size}")
        print(f"   Learning rate: {learning_rate}")
        print(f"   Device: {device}")
        
        # Обучение
        self.model.train()
        for epoch in range(epochs):
            total_loss = 0
            progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
            
            for batch in progress_bar:
                # Перенос на устройство
                anchor_input_ids = batch['anchor_input_ids'].to(device)
                anchor_attention_mask = batch['anchor_attention_mask'].to(device)
                positive_input_ids = batch['positive_input_ids'].to(device)
                positive_attention_mask = batch['positive_attention_mask'].to(device)
                negative_input_ids = batch['negative_input_ids'].to(device)
                negative_attention_mask = batch['negative_attention_mask'].to(device)
                
                # Обнуление градиентов
                optimizer.zero_grad()
                
                # Прямой проход
                outputs = self.model(
                    anchor_input_ids=anchor_input_ids,
                    anchor_attention_mask=anchor_attention_mask,
                    positive_input_ids=positive_input_ids,
                    positive_attention_mask=positive_attention_mask,
                    negative_input_ids=negative_input_ids,
                    negative_attention_mask=negative_attention_mask
                )
                
                # Контрастивная потеря
                contrastive_loss_value = contrastive_loss(
                    outputs['anchor_embeddings'],
                    outputs['positive_embeddings'],
                    outputs['negative_embeddings']
                )
                
                total_loss += contrastive_loss_value.item()
                
                # Обратный проход
                contrastive_loss_value.backward()
                optimizer.step()
                
                # Обновление прогресс-бара
                progress_bar.set_postfix({'loss': f'{contrastive_loss_value.item():.4f}'})
            
            # Валидация
            val_loss = self.evaluate_contrastive(val_loader, device, contrastive_loss)
            avg_train_loss = total_loss / len(train_loader)
            
            print(f"📈 Epoch {epoch+1}: Train Loss: {avg_train_loss:.4f}, Val Loss: {val_loss:.4f}")
        
        print(f"✅ Контрастивное обучение завершено!")
        
    def evaluate_contrastive(self, data_loader: DataLoader, device: torch.device, contrastive_loss) -> float:
        """Оценка контрастивной модели"""
        self.model.eval()
        total_loss = 0
        
        with torch.no_grad():
            for batch in data_loader:
                anchor_input_ids = batch['anchor_input_ids'].to(device)
                anchor_attention_mask = batch['anchor_attention_mask'].to(device)
                positive_input_ids = batch['positive_input_ids'].to(device)
                positive_attention_mask = batch['positive_attention_mask'].to(device)
                negative_input_ids = batch['negative_input_ids'].to(device)
                negative_attention_mask = batch['negative_attention_mask'].to(device)
                
                outputs = self.model(
                    anchor_input_ids=anchor_input_ids,
                    anchor_attention_mask=anchor_attention_mask,
                    positive_input_ids=positive_input_ids,
                    positive_attention_mask=positive_attention_mask,
                    negative_input_ids=negative_input_ids,
                    negative_attention_mask=negative_attention_mask
                )
                
                loss = contrastive_loss(
                    outputs['anchor_embeddings'],
                    outputs['positive_embeddings'],
                    outputs['negative_embeddings']
                )
                
                total_loss += loss.item()
        
        self.model.train()
        return total_loss / len(data_loader)
    
    def save_contrastive_model(self, output_path: str):
        """Сохранение контрастивной модели"""
        print(f"💾 Сохранение контрастивной модели в {output_path}...")
        
        # Сохранение модели
        torch.save(self.model.state_dict(), f"{output_path}/contrastive_model.pt")
        
        # Сохранение токенизатора
        self.tokenizer.save_pretrained(output_path)
        
        print(f"✅ Контрастивная модель сохранена в {output_path}")

def test_contrastive_model():
    """Тестирование контрастивной модели"""
    print("\n🧪 ТЕСТ КОНТРАСТИВНОЙ МОДЕЛИ")
    print("=" * 50)
    
    try:
        # Загрузка модели
        model = ContrastiveCarNERModel(
            AutoModelForTokenClassification.from_pretrained("./final-improved-model")
        )
        tokenizer = AutoTokenizer.from_pretrained("./final-improved-model")
        
        # Тестовые запросы
        test_queries = [
            "Ищу BMW X5 2022 года",
            "Хочу бмв х5 2022 г.в.",  # Похожий запрос
            "Продаю Toyota Camry 2019 года",  # Разный запрос
            "Нужен тойота камри 2019 г.в."  # Похожий к предыдущему
        ]
        
        print(f"📝 Тестирование на {len(test_queries)} запросах...")
        
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model.to(device)
        model.eval()
        
        embeddings = []
        
        for i, query in enumerate(test_queries):
            print(f"\n🔍 ТЕСТ {i+1}: {query}")
            print("-" * 40)
            
            # Токенизация
            inputs = tokenizer(query, return_tensors="pt", padding=True, truncation=True)
            inputs = {k: v.to(device) for k, v in inputs.items()}
            
            # Получение эмбеддингов
            with torch.no_grad():
                outputs = model.base_model(**inputs, output_hidden_states=True)
                embedding = outputs.hidden_states[-1].mean(dim=1)  # [1, 768]
                embeddings.append(embedding.cpu())
            
            print(f"📊 Размер эмбеддинга: {embedding.shape}")
        
        # Вычисление сходства между эмбеддингами
        print(f"\n📈 АНАЛИЗ СХОДСТВА ЭМБЕДДИНГОВ:")
        print("-" * 40)
        
        for i in range(len(embeddings)):
            for j in range(i + 1, len(embeddings)):
                similarity = F.cosine_similarity(embeddings[i], embeddings[j], dim=1).item()
                print(f"   Запрос {i+1} ↔ Запрос {j+1}: {similarity:.4f}")
        
        print(f"\n✅ ТЕСТ КОНТРАСТИВНОЙ МОДЕЛИ ЗАВЕРШЕН!")
        
    except Exception as e:
        print(f"❌ Ошибка при тестировании: {e}")

def main():
    """Основная функция"""
    # Инициализация контрастивного тренера
    trainer = ContrastiveTrainer("./final-improved-model")
    
    # Загрузка датасетов
    trainer.load_datasets("robust_train.json", "robust_val.json")
    
    # Контрастивное обучение
    trainer.train_contrastive(epochs=5, batch_size=4, learning_rate=1e-4)
    
    # Сохранение модели
    trainer.save_contrastive_model("./contrastive-model")
    
    # Тестирование
    test_contrastive_model()
    
    print("\n🎉 КОНТРАСТИВНОЕ ОБУЧЕНИЕ ЗАВЕРШЕНО!")
    print("📁 Контрастивная модель сохранена в: ./contrastive-model")

if __name__ == "__main__":
    main()
