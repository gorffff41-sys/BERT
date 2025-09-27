#!/usr/bin/env python3
"""
Скрипт дообучения модели на целевом датасете
"""

import os
import json
import torch
import numpy as np
from typing import List, Dict, Any, Tuple
import warnings
warnings.filterwarnings("ignore")

# Отключаем TensorFlow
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

class FineTuningTrainer:
    """Класс для дообучения модели на целевом датасете"""
    
    def __init__(self, base_model_path: str = "./car-ner-model"):
        self.base_model_path = base_model_path
        self.load_base_model()
        
    def load_base_model(self):
        """Загрузка базовой модели"""
        print(f"📥 Загрузка базовой модели из {self.base_model_path}...")
        
        self.tokenizer = AutoTokenizer.from_pretrained(self.base_model_path)
        self.model = AutoModelForTokenClassification.from_pretrained(self.base_model_path)
        self.id2label = self.model.config.id2label
        self.label2id = self.model.config.label2id
        
        print("✅ Базовая модель загружена успешно!")
        
    def load_targeted_dataset(self, dataset_path: str) -> Dict[str, List[Dict[str, Any]]]:
        """Загрузка целевого датасета"""
        dataset = {}
        
        for split in ['train', 'val', 'test']:
            file_path = os.path.join(dataset_path, f"targeted_{split}.json")
            if os.path.exists(file_path):
                with open(file_path, 'r', encoding='utf-8') as f:
                    dataset[split] = json.load(f)
                print(f"✅ Загружен {split} датасет: {len(dataset[split])} примеров")
            else:
                print(f"⚠️ Файл {file_path} не найден")
        
        return dataset
    
    def prepare_dataset_for_training(self, examples: List[Dict[str, Any]]) -> Dataset:
        """Подготовка датасета для обучения"""
        texts = []
        labels = []
        
        for example in examples:
            text = example['text']
            entities = example['entities']
            
            # Простая токенизация по словам
            words = text.split()
            word_labels = ['O'] * len(words)
            
            # Разметка сущностей
            for entity in entities:
                entity_text = entity['text'] if 'text' in entity else text[entity['start']:entity['end']]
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
    
    def tokenize_and_align_labels(self, examples):
        """Токенизация и выравнивание меток"""
        tokenized_inputs = self.tokenizer(
            examples["text"],
            truncation=True,
            padding=True,
            max_length=256,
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
    
    def compute_metrics(self, p):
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
    
    def fine_tune_model(self, dataset_path: str, output_dir: str = "./fine-tuned-model"):
        """Дообучение модели на целевом датасете"""
        
        print("🎯 Начало дообучения модели на целевом датасете")
        print("="*60)
        
        # Загрузка датасета
        dataset = self.load_targeted_dataset(dataset_path)
        
        if not dataset:
            print("❌ Не удалось загрузить датасет")
            return None
        
        # Подготовка датасетов
        train_dataset = self.prepare_dataset_for_training(dataset['train'])
        val_dataset = self.prepare_dataset_for_training(dataset['val'])
        
        print(f"📊 Подготовлены датасеты:")
        print(f"   Обучающий: {len(train_dataset)} примеров")
        print(f"   Валидационный: {len(val_dataset)} примеров")
        
        # Аргументы обучения для дообучения
        training_args = TrainingArguments(
            output_dir=output_dir,
            learning_rate=1e-5,  # Меньший learning rate для дообучения
            per_device_train_batch_size=8,
            per_device_eval_batch_size=8,
            num_train_epochs=3,  # Меньше эпох для дообучения
            weight_decay=0.01,
            warmup_ratio=0.1,
            evaluation_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="f1",
            greater_is_better=True,
            save_total_limit=2,
            logging_steps=10,
            eval_steps=50,
            seed=42,
            report_to="none",
            fp16=False,
            dataloader_pin_memory=False,
        )
        
        # Data collator
        data_collator = DataCollatorForTokenClassification(self.tokenizer)
        
        # Тренер
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            tokenizer=self.tokenizer,
            data_collator=data_collator,
            compute_metrics=self.compute_metrics,
        )
        
        # Дообучение
        print("🚀 Начало дообучения...")
        trainer.train()
        
        # Сохранение модели
        print("💾 Сохранение дообученной модели...")
        trainer.save_model()
        self.tokenizer.save_pretrained(output_dir)
        
        # Оценка на тестовом наборе
        if 'test' in dataset:
            print("📈 Оценка на тестовом наборе...")
            test_dataset = self.prepare_dataset_for_training(dataset['test'])
            test_results = trainer.evaluate(test_dataset)
            print(f"   F1-score: {test_results['eval_f1']:.4f}")
            print(f"   Precision: {test_results['eval_precision']:.4f}")
            print(f"   Recall: {test_results['eval_recall']:.4f}")
        
        print("✅ Дообучение завершено!")
        print(f"📁 Дообученная модель сохранена в: {output_dir}")
        
        return trainer

def main():
    """Основная функция для дообучения модели"""
    
    print("🎯 ДООБУЧЕНИЕ МОДЕЛИ НА ЦЕЛЕВОМ ДАТАСЕТЕ")
    print("="*60)
    
    # Инициализация тренера
    trainer = FineTuningTrainer()
    
    # Дообучение модели
    fine_tuned_trainer = trainer.fine_tune_model(
        dataset_path="./targeted_dataset",
        output_dir="./fine-tuned-model"
    )
    
    if fine_tuned_trainer:
        print("\n🎉 Дообучение успешно завершено!")
        print("="*60)
        print("📋 Следующие шаги:")
        print("   1. Протестировать дообученную модель")
        print("   2. Сравнить качество до/после дообучения")
        print("   3. Интегрировать в основную систему")
        print("   4. Провести A/B тестирование")
    else:
        print("❌ Ошибка при дообучении модели")

if __name__ == "__main__":
    main()
