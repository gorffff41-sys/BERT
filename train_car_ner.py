#!/usr/bin/env python3
"""
Единый файл для установки зависимостей, запуска дообучения и использования GPU
Car NER System - Complete Training Pipeline
"""

import os
import sys
import subprocess
import json
import torch
import time
import random
from pathlib import Path
from typing import List, Dict, Any

# Отключаем TensorFlow для избежания конфликтов
os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["USE_TF"] = "0"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

class CarNERTrainer:
    """Единый класс для полного пайплайна обучения Car NER системы"""
    
    def __init__(self):
        self.device = self.setup_gpu()
        self.setup_directories()
        
    def setup_gpu(self):
        """Настройка и оптимизация GPU"""
        print("🚀 НАСТРОЙКА GPU")
        print("=" * 50)
        
        if torch.cuda.is_available():
            # Оптимизация GPU
            gpu_settings = {
                "CUDA_VISIBLE_DEVICES": "0",
                "TORCH_CUDA_ARCH_LIST": "6.0;6.1;7.0;7.5;8.0;8.6",
                "PYTORCH_CUDA_ALLOC_CONF": "max_split_size_mb:512",
                "CUDA_LAUNCH_BLOCKING": "0",
                "TORCH_USE_CUDA_DSA": "1"
            }
            
            for key, value in gpu_settings.items():
                os.environ[key] = value
                print(f"✅ {key} = {value}")
            
            # Информация о GPU
            gpu_name = torch.cuda.get_device_name(0)
            gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
            gpu_count = torch.cuda.device_count()
            
            print(f"\n📊 GPU ИНФОРМАЦИЯ:")
            print(f"   Название: {gpu_name}")
            print(f"   Память: {gpu_memory:.1f} GB")
            print(f"   Количество: {gpu_count}")
            
            # Очистка кэша
            torch.cuda.empty_cache()
            print("✅ Кэш GPU очищен")
            
            return "cuda"
        else:
            print("⚠️  GPU не обнаружен, используется CPU")
            return "cpu"
    
    def setup_directories(self):
        """Создание необходимых директорий"""
        directories = ["./models", "./data", "./logs", "./checkpoints"]
        for directory in directories:
            Path(directory).mkdir(exist_ok=True)
            print(f"📁 Создана директория: {directory}")
    
    def install_dependencies(self):
        """Установка всех необходимых зависимостей"""
        print("\n📦 УСТАНОВКА ЗАВИСИМОСТЕЙ")
        print("=" * 50)
        
        # Определяем версию CUDA для PyTorch
        cuda_version = torch.version.cuda if torch.cuda.is_available() else None
        
        dependencies = [
            "numpy>=2.1.0",
            "tqdm>=4.65.0",
            "seqeval>=1.2.2",
            "scikit-learn>=1.3.0",
            "pymorphy2>=0.9.1",
            "transliterate>=1.10.2",
            "matplotlib>=3.7.0",
            "seaborn>=0.12.0",
            "pandas>=2.0.0",
            "requests>=2.31.0"
        ]
        
        # Добавляем PyTorch с правильной версией CUDA
        if cuda_version:
            torch_index = f"https://download.pytorch.org/whl/cu{cuda_version.replace('.', '')}"
            dependencies.insert(0, f"torch --index-url {torch_index}")
            dependencies.insert(1, f"torchvision --index-url {torch_index}")
            dependencies.insert(2, f"torchaudio --index-url {torch_index}")
        else:
            dependencies.insert(0, "torch>=2.0.0")
            dependencies.insert(1, "torchvision>=0.15.0")
            dependencies.insert(2, "torchaudio>=2.0.0")
        
        # Добавляем transformers
        dependencies.extend([
            "transformers>=4.45.2",
            "tokenizers>=0.20.3",
            "accelerate>=1.1.1"
        ])
        
        for dep in dependencies:
            try:
                print(f"📥 Установка {dep.split()[0]}...")
                subprocess.run([sys.executable, "-m", "pip", "install", dep, "--upgrade", "--quiet"], 
                             check=True, capture_output=True, text=True)
                print(f"✅ {dep.split()[0]}")
            except subprocess.CalledProcessError as e:
                print(f"❌ Ошибка установки {dep.split()[0]}: {e}")
                return False
        
        print("✅ Все зависимости установлены успешно!")
        return True
    
    def load_unique_values(self):
        """Загрузка уникальных значений из файла"""
        print("\n📥 ЗАГРУЗКА ДАННЫХ")
        print("=" * 50)
        
        if not Path("unique_values_final.json").exists():
            print("❌ Файл unique_values_final.json не найден")
            return None
        
        with open("unique_values_final.json", "r", encoding="utf-8") as f:
            unique_values = json.load(f)
        
        print(f"✅ Загружено {len(unique_values)} категорий данных")
        return unique_values
    
    def generate_characteristics_data(self, unique_values):
        """Генерация данных для обучения характеристик"""
        print("\n📝 ГЕНЕРАЦИЯ ДАННЫХ ХАРАКТЕРИСТИК")
        print("=" * 50)
        
        # Расширенные характеристики
        characteristics = {
            'ENGINE_TYPE': ['бензин', 'дизель', 'гибрид', 'электрический', 'газ', 'гибрид (бензин/электрический)', 'гибрид (дизель/электрический)'],
            'GEARBOX_TYPE': ['автомат', 'механика', 'вариатор', 'робот', 'секвентальная'],
            'DRIVETRAIN': ['передний', 'задний', 'полный', 'подключаемый полный'],
            'BODY_TYPE': ['седан', 'хэтчбек', 'универсал', 'кроссовер', 'внедорожник', 'купе', 'кабриолет', 'минивэн', 'пикап', 'фургон', 'лифтбек', 'fastback'],
            'CAR_COLOR': [
                'белый', 'черный', 'серый', 'серебристый', 'синий', 'красный', 'зеленый', 
                'желтый', 'оранжевый', 'фиолетовый', 'коричневый', 'бежевый', 'золотистый',
                'бордовый', 'бирюзовый', 'розовый', 'хаки', 'графитовый', 'медный', 'перламутровый'
            ],
            'CITY': [
                'Москва', 'Санкт-Петербург', 'Краснодар', 'Воронеж', 'Новосибирск', 
                'Екатеринбург', 'Казань', 'Нижний Новгород', 'Ростов-на-Дону', 'Сочи',
                'Калининград', 'Владивосток', 'Красноярск', 'Самара', 'Уфа', 'Пермь'
            ],
            'MILEAGE': list(range(0, 500001, 10000)),
            'DOORS': [2, 3, 4, 5, 6],
            'WHEEL_TYPE': ['левый', 'правый'],
            'OWNERS': list(range(1, 11)),
            'YEAR': list(range(1990, 2025)),
            'CAR_BRAND': unique_values.get('CAR_BRAND', []),
            'CAR_MODEL': unique_values.get('CAR_MODEL', []),
            'CAR_YEAR': unique_values.get('CAR_YEAR', [])
        }
        
        # Генерация данных по уровням
        all_data = []
        
        # Уровень 1: Простые характеристики
        print("📝 Генерация уровня 1: Простые характеристики...")
        level1_data = self.generate_level_data(characteristics, 2000, "simple")
        all_data.extend(level1_data)
        
        # Уровень 2: Кузов и цвета
        print("📝 Генерация уровня 2: Кузов и цвета...")
        level2_data = self.generate_level_data(characteristics, 1500, "body_color")
        all_data.extend(level2_data)
        
        # Уровень 3: Цены и пробег
        print("📝 Генерация уровня 3: Цены и пробег...")
        level3_data = self.generate_level_data(characteristics, 1000, "price_mileage")
        all_data.extend(level3_data)
        
        # Уровень 4: Все характеристики
        print("📝 Генерация уровня 4: Все характеристики...")
        level4_data = self.generate_level_data(characteristics, 800, "all")
        all_data.extend(level4_data)
        
        # Уровень 5: Максимально сложные
        print("📝 Генерация уровня 5: Максимально сложные...")
        level5_data = self.generate_level_data(characteristics, 600, "complex")
        all_data.extend(level5_data)
        
        print(f"✅ Сгенерировано {len(all_data)} примеров")
        return all_data, characteristics
    
    def generate_level_data(self, characteristics, num_samples, level_type):
        """Генерация данных для конкретного уровня"""
        templates = {
            "simple": [
                "Ищу {brand} {model} с {engine_type} двигателем",
                "Хочу {brand} {model} с {gearbox_type} КПП",
                "Нужен {brand} {model} с {drivetrain} приводом"
            ],
            "body_color": [
                "Ищу {brand} {model} {year} года, {color} {body_type}",
                "Хочу {brand} {model} {year} г.в., {color} цвет, {body_type}",
                "Продаю {brand} {model} {year} года, {color} {body_type}"
            ],
            "price_mileage": [
                "Ищу {brand} {model} {year} года, пробег до {mileage} км, бюджет {price} руб",
                "Хочу {brand} {model} {year} г.в., пробег {mileage} км, цена {price} руб",
                "Продаю {brand} {model} {year} года, {mileage} км, {price} руб"
            ],
            "all": [
                "Ищу {brand} {model} {year} года, {color} {body_type}, {engine_type} двигатель, {gearbox_type} КПП, {drivetrain} привод",
                "Хочу {brand} {model} {year} г.в., {color} цвет, {body_type}, пробег до {mileage} км, бюджет {price} руб"
            ],
            "complex": [
                "Ищу {brand} {model} {year} года, {color} {body_type}, {engine_type} двигатель, {gearbox_type} КПП, {drivetrain} привод, {doors} двери, {wheel_type} руль",
                "Хочу {brand} {model} {year} г.в., {color} цвет, {body_type}, пробег до {mileage} км, {owners} владелец, в {city}"
            ]
        }
        
        data = []
        brands = ['BMW', 'Toyota', 'Audi', 'Mercedes', 'Honda', 'Ford', 'Lexus', 'Tesla', 'Hyundai', 'Kia']
        models = ['X5', 'Camry', 'A4', 'C-Class', 'Civic', 'Focus', 'RX', 'Model 3', 'Solaris', 'Rio']
        years = list(range(2015, 2024))
        
        for _ in range(num_samples):
            brand = random.choice(brands)
            model = random.choice(models)
            year = random.choice(years)
            
            # Выбираем характеристики в зависимости от уровня
            if level_type == "simple":
                engine_type = random.choice(characteristics['ENGINE_TYPE'])
                gearbox_type = random.choice(characteristics['GEARBOX_TYPE'])
                drivetrain = random.choice(characteristics['DRIVETRAIN'])
                template = random.choice(templates[level_type])
                text = template.format(brand=brand, model=model, engine_type=engine_type, gearbox_type=gearbox_type, drivetrain=drivetrain)
            elif level_type == "body_color":
                color = random.choice(characteristics['CAR_COLOR'])
                body_type = random.choice(characteristics['BODY_TYPE'])
                template = random.choice(templates[level_type])
                text = template.format(brand=brand, model=model, year=year, color=color, body_type=body_type)
            elif level_type == "price_mileage":
                mileage = random.choice(characteristics['MILEAGE'])
                price = random.randint(500000, 10000000)
                template = random.choice(templates[level_type])
                text = template.format(brand=brand, model=model, year=year, mileage=mileage, price=price)
            elif level_type == "all":
                color = random.choice(characteristics['CAR_COLOR'])
                body_type = random.choice(characteristics['BODY_TYPE'])
                engine_type = random.choice(characteristics['ENGINE_TYPE'])
                gearbox_type = random.choice(characteristics['GEARBOX_TYPE'])
                drivetrain = random.choice(characteristics['DRIVETRAIN'])
                mileage = random.choice(characteristics['MILEAGE'])
                price = random.randint(500000, 10000000)
                template = random.choice(templates[level_type])
                text = template.format(brand=brand, model=model, year=year, color=color, body_type=body_type, 
                                     engine_type=engine_type, gearbox_type=gearbox_type, drivetrain=drivetrain, 
                                     mileage=mileage, price=price)
            else:  # complex
                color = random.choice(characteristics['CAR_COLOR'])
                body_type = random.choice(characteristics['BODY_TYPE'])
                engine_type = random.choice(characteristics['ENGINE_TYPE'])
                gearbox_type = random.choice(characteristics['GEARBOX_TYPE'])
                drivetrain = random.choice(characteristics['DRIVETRAIN'])
                doors = random.choice(characteristics['DOORS'])
                wheel_type = random.choice(characteristics['WHEEL_TYPE'])
                owners = random.choice(characteristics['OWNERS'])
                mileage = random.choice(characteristics['MILEAGE'])
                city = random.choice(characteristics['CITY'])
                template = random.choice(templates[level_type])
                text = template.format(brand=brand, model=model, year=year, color=color, body_type=body_type,
                                     engine_type=engine_type, gearbox_type=gearbox_type, drivetrain=drivetrain,
                                     doors=doors, wheel_type=wheel_type, owners=owners, mileage=mileage, city=city)
            
            # Создаем простые сущности
            entities = []
            if brand in text:
                start = text.find(brand)
                entities.append({"start": start, "end": start + len(brand), "label": "CAR_BRAND"})
            if model in text:
                start = text.find(model)
                entities.append({"start": start, "end": start + len(model), "label": "CAR_MODEL"})
            if str(year) in text:
                start = text.find(str(year))
                entities.append({"start": start, "end": start + len(str(year)), "label": "CAR_YEAR"})
            
            data.append({"text": text, "entities": entities})
        
        return data
    
    def generate_cyrillic_data(self):
        """Генерация кириллических данных"""
        print("\n📝 ГЕНЕРАЦИЯ КИРИЛЛИЧЕСКИХ ДАННЫХ")
        print("=" * 50)
        
        # Расширенная база кириллических терминов
        cyrillic_mappings = {
            'BMW': ['бмв', 'БМВ', 'bmw'],
            'Audi': ['ауди', 'АУДИ', 'audi'],
            'Toyota': ['тойота', 'ТОЙОТА', 'toyota'],
            'Mercedes': ['мерседес', 'МЕРСЕДЕС', 'mercedes'],
            'Volkswagen': ['фольксваген', 'ФОЛЬКСВАГЕН', 'volkswagen'],
            'Honda': ['хонда', 'ХОНДА', 'honda'],
            'Ford': ['форд', 'ФОРД', 'ford'],
            'Lexus': ['лексус', 'ЛЕКСУС', 'lexus'],
            'Tesla': ['тесла', 'ТЕСЛА', 'tesla'],
            'Nissan': ['ниссан', 'НИССАН', 'nissan'],
            'Hyundai': ['хендай', 'ХЕНДАЙ', 'hyundai'],
            'Kia': ['киа', 'КИА', 'kia'],
            'Skoda': ['шкода', 'ШКОДА', 'skoda'],
            'Haval': ['хавал', 'ХАВАЛ', 'haval'],
            'Geely': ['джили', 'ДЖИЛИ', 'geely'],
            'Chery': ['чери', 'ЧЕРИ', 'chery'],
            'Lada': ['лада', 'ЛАДА', 'lada'],
            'Volvo': ['вольво', 'ВОЛЬВО', 'volvo'],
            'Mazda': ['мазда', 'МАЗДА', 'mazda'],
            'Subaru': ['субару', 'СУБАРУ', 'subaru'],
            'X5': ['х5', 'Х5', 'x5'],
            'X6': ['х6', 'Х6', 'x6'],
            'X3': ['х3', 'Х3', 'x3'],
            'Camry': ['камри', 'КАМРИ', 'camry'],
            'Civic': ['сивик', 'СИВИК', 'civic'],
            'A4': ['а4', 'А4', 'a4'],
            'A6': ['а6', 'А6', 'a6'],
            'Q5': ['к5', 'К5', 'q5'],
            'Q7': ['к7', 'К7', 'q7'],
            'Golf': ['гольф', 'ГОЛЬФ', 'golf'],
            'Passat': ['пассат', 'ПАССАТ', 'passat'],
            'Focus': ['фокус', 'ФОКУС', 'focus'],
            'RAV4': ['рав4', 'РАВ4', 'rav4'],
            'RX': ['рх', 'РХ', 'rx'],
            'Model 3': ['модел 3', 'МОДЕЛ 3', 'model 3']
        }
        
        templates = [
            "Ищу {brand} {model} {year} года",
            "Хочу {brand} {model} {year} г.в.",
            "Продаю {brand} {model} {year} года",
            "Нужен {brand} {model} {year}",
            "Куплю {brand} {model} {year} года",
            "Продам {brand} {model} {year} г.в."
        ]
        
        data = []
        years = ['2018', '2019', '2020', '2021', '2022', '2023']
        
        for _ in range(2000):
            # Выбираем случайный бренд и его кириллический вариант
            brand = random.choice(list(cyrillic_mappings.keys()))
            brand_variant = random.choice(cyrillic_mappings[brand])
            
            # Выбираем модель для этого бренда
            if brand in ['BMW', 'Audi', 'Toyota', 'Mercedes', 'Volkswagen', 'Honda', 'Ford', 'Lexus', 'Tesla']:
                model = random.choice(['X5', 'A4', 'Camry', 'C-Class', 'Civic', 'Focus', 'RX', 'Model 3'])
                if model in cyrillic_mappings:
                    model_variant = random.choice(cyrillic_mappings[model])
                else:
                    model_variant = model
            else:
                model = random.choice(['X5', 'A4', 'Camry', 'C-Class', 'Civic', 'Focus', 'RX', 'Model 3'])
                model_variant = model
            
            year = random.choice(years)
            template = random.choice(templates)
            
            text = template.format(brand=brand_variant, model=model_variant, year=year)
            
            # Создаем сущности
            entities = []
            if brand_variant in text:
                start = text.find(brand_variant)
                entities.append({"start": start, "end": start + len(brand_variant), "label": "CAR_BRAND"})
            if model_variant in text:
                start = text.find(model_variant)
                entities.append({"start": start, "end": start + len(model_variant), "label": "CAR_MODEL"})
            if year in text:
                start = text.find(year)
                entities.append({"start": start, "end": start + len(year), "label": "CAR_YEAR"})
            
            data.append({"text": text, "entities": entities})
        
        print(f"✅ Сгенерировано {len(data)} кириллических примеров")
        return data
    
    def setup_model_and_tokenizer(self):
        """Настройка модели и токенизатора"""
        print("\n🔧 НАСТРОЙКА МОДЕЛИ И ТОКЕНИЗАТОРА")
        print("=" * 50)
        
        try:
            from transformers import AutoTokenizer, AutoModelForTokenClassification
            
            model_name = "cointegrated/rubert-tiny"
            print(f"📥 Загрузка модели {model_name}...")
            
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            model = AutoModelForTokenClassification.from_pretrained(
                model_name,
                num_labels=20,
                ignore_mismatched_sizes=True
            )
            
            # Добавление автомобильных терминов
            car_terms = [
                'бмв', 'ауди', 'тойота', 'мерседес', 'фольксваген', 'хонда', 'форд', 'лексус', 'тесла',
                'х5', 'х6', 'х3', 'камри', 'сивик', 'а4', 'а6', 'к5', 'к7', 'гольф', 'пассат', 'фокус',
                'рав4', 'рх', 'модел', 'бензин', 'дизель', 'гибрид', 'электрический', 'автомат', 'механика',
                'передний', 'задний', 'полный', 'седан', 'хэтчбек', 'универсал', 'кроссовер', 'внедорожник',
                'красный', 'синий', 'белый', 'черный', 'серый', 'зеленый', 'москва', 'санкт-петербург',
                'тысяч', 'миллион', 'километров', 'рублей'
            ]
            
            tokenizer.add_tokens(car_terms)
            model.resize_token_embeddings(len(tokenizer))
            
            print(f"✅ Модель настроена, словарь: {len(tokenizer)} токенов")
            return model, tokenizer
            
        except Exception as e:
            print(f"❌ Ошибка настройки модели: {e}")
            return None, None
    
    def train_model(self, model, tokenizer, training_data):
        """Обучение модели"""
        print("\n🎯 ОБУЧЕНИЕ МОДЕЛИ")
        print("=" * 50)
        
        try:
            from torch.utils.data import Dataset, DataLoader
            from torch.optim import AdamW
            from tqdm import tqdm
            
            # Простой датасет
            class SimpleDataset(Dataset):
                def __init__(self, data, tokenizer, max_length=256):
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
                    labels = [0] * self.max_length
                    for entity in entities:
                        start = entity['start']
                        end = entity['end']
                        entity_type = entity['label']
                        
                        # Простое маппинг типов
                        type_mapping = {
                            'CAR_BRAND': 1, 'CAR_MODEL': 2, 'CAR_YEAR': 3,
                            'ENGINE_TYPE': 4, 'GEARBOX_TYPE': 5, 'DRIVETRAIN': 6,
                            'BODY_TYPE': 7, 'CAR_COLOR': 8, 'CITY': 9,
                            'PRICE': 10, 'MILEAGE': 11, 'DOORS': 12,
                            'WHEEL_TYPE': 13, 'OWNERS': 14
                        }
                        
                        if entity_type in type_mapping:
                            label_id = type_mapping[entity_type]
                            # Простая разметка (упрощенная)
                            if start < self.max_length:
                                labels[start] = label_id
                    
                    return {
                        'input_ids': encoding['input_ids'].squeeze(),
                        'attention_mask': encoding['attention_mask'].squeeze(),
                        'labels': torch.tensor(labels, dtype=torch.long)
                    }
            
            # Создание датасета
            dataset = SimpleDataset(training_data, tokenizer)
            dataloader = DataLoader(dataset, batch_size=4, shuffle=True)
            
            # Настройка оптимизатора
            optimizer = AdamW(model.parameters(), lr=2e-5)
            model.to(self.device)
            model.train()
            
            # Обучение
            num_epochs = 3
            print(f"🚀 Начало обучения на {len(training_data)} примерах...")
            
            for epoch in range(num_epochs):
                total_loss = 0
                progress_bar = tqdm(dataloader, desc=f"Эпоха {epoch+1}/{num_epochs}")
                
                for batch in progress_bar:
                    optimizer.zero_grad()
                    
                    input_ids = batch['input_ids'].to(self.device)
                    attention_mask = batch['attention_mask'].to(self.device)
                    labels = batch['labels'].to(self.device)
                    
                    outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                    loss = outputs.loss
                    
                    loss.backward()
                    optimizer.step()
                    
                    total_loss += loss.item()
                    progress_bar.set_postfix({'loss': f'{loss.item():.4f}'})
                
                avg_loss = total_loss / len(dataloader)
                print(f"✅ Эпоха {epoch+1} завершена, средний loss: {avg_loss:.4f}")
            
            print("✅ Обучение завершено!")
            return True
            
        except Exception as e:
            print(f"❌ Ошибка обучения: {e}")
            return False
    
    def save_model(self, model, tokenizer, output_path):
        """Сохранение модели"""
        print(f"\n💾 СОХРАНЕНИЕ МОДЕЛИ В {output_path}")
        print("=" * 50)
        
        try:
            model.save_pretrained(output_path)
            tokenizer.save_pretrained(output_path)
            print(f"✅ Модель сохранена в {output_path}")
            return True
        except Exception as e:
            print(f"❌ Ошибка сохранения: {e}")
            return False
    
    def test_model(self, model, tokenizer):
        """Тестирование модели"""
        print("\n🧪 ТЕСТИРОВАНИЕ МОДЕЛИ")
        print("=" * 50)
        
        test_queries = [
            "Ищу BMW X5 2022 года с пробегом 50 тыс км за 3 млн рублей",
            "Хочу красный седан с автоматом, пробег до 50к, бюджет 1.5-2 млн",
            "Продаю Toyota Camry 2019 года, пробег 80 тысяч, состояние отличное",
            "Нужен бмв х5 2022, новый, 0 км, цена до 6 млн",
            "Ищу мерседес с-класс с дизельным двигателем, год от 2020"
        ]
        
        model.eval()
        model.to(self.device)
        
        for i, query in enumerate(test_queries, 1):
            print(f"\n📝 Запрос {i}: {query}")
            
            try:
                # Токенизация
                inputs = tokenizer(query, return_tensors="pt", padding=True, truncation=True, max_length=256)
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                
                # Предсказание
                with torch.no_grad():
                    outputs = model(**inputs)
                    predictions = torch.argmax(outputs.logits, dim=-1)
                
                # Подсчет найденных сущностей
                unique_labels = torch.unique(predictions[0])
                entity_count = len([l for l in unique_labels if l.item() > 0])
                
                print(f"🎯 Найдено сущностей: {entity_count}")
                
            except Exception as e:
                print(f"❌ Ошибка обработки: {e}")
        
        print("✅ Тестирование завершено!")
    
    def run_complete_training(self):
        """Запуск полного пайплайна обучения"""
        print("🚀 ЗАПУСК ПОЛНОГО ПАЙПЛАЙНА ОБУЧЕНИЯ CAR NER СИСТЕМЫ")
        print("=" * 80)
        print(f"⏰ Время начала: {time.strftime('%Y-%m-%d %H:%M:%S')}")
        print("=" * 80)
        
        start_time = time.time()
        success_count = 0
        total_steps = 7
        
        # Шаг 1: Установка зависимостей
        print(f"\n📦 ШАГ 1/{total_steps}: УСТАНОВКА ЗАВИСИМОСТЕЙ")
        if self.install_dependencies():
            success_count += 1
        
        # Шаг 2: Загрузка данных
        print(f"\n📥 ШАГ 2/{total_steps}: ЗАГРУЗКА ДАННЫХ")
        unique_values = self.load_unique_values()
        if unique_values:
            success_count += 1
        
        # Шаг 3: Генерация данных характеристик
        print(f"\n📝 ШАГ 3/{total_steps}: ГЕНЕРАЦИЯ ДАННЫХ ХАРАКТЕРИСТИК")
        characteristics_data, characteristics = self.generate_characteristics_data(unique_values)
        if characteristics_data:
            success_count += 1
        
        # Шаг 4: Генерация кириллических данных
        print(f"\n🔤 ШАГ 4/{total_steps}: ГЕНЕРАЦИЯ КИРИЛЛИЧЕСКИХ ДАННЫХ")
        cyrillic_data = self.generate_cyrillic_data()
        if cyrillic_data:
            success_count += 1
        
        # Шаг 5: Настройка модели
        print(f"\n🔧 ШАГ 5/{total_steps}: НАСТРОЙКА МОДЕЛИ")
        model, tokenizer = self.setup_model_and_tokenizer()
        if model and tokenizer:
            success_count += 1
        
        # Шаг 6: Обучение модели
        print(f"\n🎯 ШАГ 6/{total_steps}: ОБУЧЕНИЕ МОДЕЛИ")
        all_training_data = characteristics_data + cyrillic_data
        if self.train_model(model, tokenizer, all_training_data):
            success_count += 1
        
        # Шаг 7: Сохранение и тестирование
        print(f"\n💾 ШАГ 7/{total_steps}: СОХРАНЕНИЕ И ТЕСТИРОВАНИЕ")
        if self.save_model(model, tokenizer, "./final-car-ner-model"):
            self.test_model(model, tokenizer)
            success_count += 1
        
        # Итоговая статистика
        end_time = time.time()
        duration = end_time - start_time
        
        print("\n" + "=" * 80)
        print("🏁 ИТОГОВАЯ СТАТИСТИКА")
        print("=" * 80)
        print(f"✅ Успешно выполнено: {success_count}/{total_steps} шагов")
        print(f"⏱️  Общее время: {duration/60:.1f} минут")
        print(f"🔧 Устройство: {self.device}")
        print(f"📊 Всего примеров: {len(all_training_data) if 'all_training_data' in locals() else 0}")
        
        if success_count == total_steps:
            print("🎉 ВСЕ ОБУЧЕНИЯ ЗАВЕРШЕНЫ УСПЕШНО!")
            print("📁 Модель сохранена в: ./final-car-ner-model/")
        else:
            print(f"⚠️  Завершено частично: {success_count}/{total_steps} шагов")
        
        print("=" * 80)
        
        return success_count == total_steps

def main():
    """Главная функция"""
    print("🎯 CAR NER SYSTEM - COMPLETE TRAINING PIPELINE")
    print("=" * 60)
    
    trainer = CarNERTrainer()
    
    try:
        success = trainer.run_complete_training()
        
        if success:
            print("\n🎉 ПАЙПЛАЙН ОБУЧЕНИЯ ЗАВЕРШЕН УСПЕШНО!")
            print("🚀 Система готова к использованию!")
        else:
            print("\n⚠️  ПАЙПЛАЙН ЗАВЕРШЕН С ОШИБКАМИ")
            print("🔍 Проверьте логи выше для диагностики")
            
    except KeyboardInterrupt:
        print("\n⏹️  Обучение прервано пользователем")
    except Exception as e:
        print(f"\n❌ Критическая ошибка: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
