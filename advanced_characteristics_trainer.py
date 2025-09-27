#!/usr/bin/env python3
"""
Многоуровневое обучение для выявления автомобильных характеристик
Специализированное обучение для ENGINE_TYPE, GEARBOX_TYPE, DRIVETRAIN, BODY_TYPE, CAR_COLOR, PRICE, MILEAGE
"""

import os
import json
import torch
import torch.nn as nn
import numpy as np
import random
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

class AdvancedCharacteristicsTrainer:
    """Многоуровневый тренер для автомобильных характеристик"""
    
    def __init__(self, model_path: str = "./production-car-ner-model"):
        self.model_path = model_path
        self.load_unique_values()
        self.setup_tokenizer()
        self.setup_model()
        
    def load_unique_values(self):
        """Загрузка уникальных значений из файла"""
        print("📥 Загрузка уникальных значений...")
        with open("unique_values_final.json", "r", encoding="utf-8") as f:
            self.unique_values = json.load(f)
        
        # Извлечение характеристик для обучения с расширенными данными
        self.characteristics = {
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
            'MILEAGE': list(range(0, 500001, 10000)),  # Диапазон от 0 до 500000 км с шагом 10000
            'DOORS': [2, 3, 4, 5, 6],
            'WHEEL_TYPE': ['левый', 'правый'],
            'OWNERS': list(range(1, 11)),  # От 1 до 10 владельцев
            'YEAR': list(range(1990, 2025)),  # Годы выпуска от 1990 до 2024
            # Дополнительные характеристики из unique_values_final.json
            'CAR_BRAND': self.unique_values.get('CAR_BRAND', []),
            'CAR_MODEL': self.unique_values.get('CAR_MODEL', []),
            'CAR_YEAR': self.unique_values.get('CAR_YEAR', [])
        }
        
        print(f"✅ Загружено характеристик:")
        for char_type, values in self.characteristics.items():
            print(f"   {char_type}: {len(values)} значений")
    
    def setup_tokenizer(self):
        """Настройка токенизатора"""
        print("📥 Загрузка токенизатора...")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        
        # Добавление специфических терминов для характеристик
        characteristic_terms = self.get_characteristic_terms()
        self.tokenizer.add_tokens(characteristic_terms)
        
        print(f"✅ Токенизатор настроен, словарь: {len(self.tokenizer)} токенов")
        
    def get_characteristic_terms(self) -> List[str]:
        """Получение терминов для характеристик"""
        terms = []
        
        # Типы двигателя (расширенные)
        terms.extend(['бензин', 'дизель', 'гибрид', 'электрический', 'газ', 'газобаллонное', 'секвентальная'])
        terms.extend(['гибрид (бензин/электрический)', 'гибрид (дизель/электрический)'])
        terms.extend(['petrol', 'diesel', 'hybrid', 'electric', 'gas', 'lpg'])
        
        # Типы КПП (расширенные)
        terms.extend(['автомат', 'механика', 'робот', 'вариатор', 'секвентальная', 'АКПП', 'МКПП', 'РКПП', 'CVT'])
        terms.extend(['automatic', 'manual', 'robot', 'cvt', 'dsg', 'amt', 'dct'])
        
        # Привод (расширенный)
        terms.extend(['передний', 'задний', 'полный', 'подключаемый полный', '4WD', 'AWD', 'FWD', 'RWD'])
        terms.extend(['front', 'rear', 'all-wheel', 'four-wheel'])
        
        # Типы кузова (расширенные)
        terms.extend(['седан', 'хэтчбек', 'универсал', 'кроссовер', 'внедорожник', 'купе', 'кабриолет', 'минивэн', 'пикап', 'фургон', 'лифтбек', 'fastback'])
        terms.extend(['sedan', 'hatchback', 'wagon', 'crossover', 'suv', 'coupe', 'convertible', 'minivan', 'pickup', 'van'])
        
        # Цвета (расширенные)
        terms.extend(['белый', 'черный', 'серый', 'серебристый', 'синий', 'красный', 'зеленый', 'желтый', 'оранжевый', 'фиолетовый', 'коричневый', 'бежевый', 'золотистый', 'бордовый', 'бирюзовый', 'розовый', 'хаки', 'графитовый', 'медный', 'перламутровый'])
        terms.extend(['red', 'blue', 'white', 'black', 'grey', 'green', 'yellow', 'orange', 'purple', 'brown', 'beige', 'gold', 'burgundy', 'turquoise', 'pink', 'khaki', 'graphite', 'copper', 'pearl'])
        
        # Города (расширенные)
        terms.extend(['москва', 'санкт-петербург', 'краснодар', 'воронеж', 'новосибирск', 'екатеринбург', 'казань', 'нижний новгород', 'ростов-на-дону', 'сочи', 'калининград', 'владивосток', 'красноярск', 'самара', 'уфа', 'пермь'])
        terms.extend(['moscow', 'st. petersburg', 'krasnodar', 'voronezh', 'novosibirsk', 'yekaterinburg', 'kazan', 'nizhny novgorod', 'rostov-on-don', 'sochi', 'kaliningrad', 'vladivostok', 'krasnoyarsk', 'samara', 'ufa', 'perm'])
        
        # Единицы измерения
        terms.extend(['тысяч', 'тыс', 'миллион', 'млн', 'километров', 'км', 'рублей', 'руб'])
        terms.extend(['thousand', 'million', 'kilometers', 'rubles'])
        
        # Дополнительные термины
        terms.extend(['левый', 'правый', 'владелец', 'владельцев', 'дверь', 'двери', 'год', 'года', 'лет'])
        terms.extend(['left', 'right', 'owner', 'owners', 'door', 'doors', 'year', 'years'])
        
        return list(set(terms))
    
    def setup_model(self):
        """Настройка модели"""
        print("📥 Загрузка модели...")
        self.model = AutoModelForTokenClassification.from_pretrained(
            self.model_path,
            num_labels=20,  # Расширенное количество меток для всех характеристик
            ignore_mismatched_sizes=True
        )
        
        # Изменение размера эмбеддингов
        self.model.resize_token_embeddings(len(self.tokenizer))
        print("✅ Модель настроена")
        
    def generate_level1_data(self, num_samples: int = 2000) -> List[Dict]:
        """Уровень 1: Простые характеристики (двигатель, КПП, привод)"""
        print("📝 Генерация данных уровня 1: Простые характеристики...")
        
        templates = [
            "Ищу {brand} {model} с {engine_type} двигателем",
            "Хочу {brand} {model} с {gearbox_type} КПП",
            "Нужен {brand} {model} с {drivetrain} приводом",
            "Продаю {brand} {model}, {engine_type} двигатель, {gearbox_type} КПП",
            "Куплю {brand} {model}, {drivetrain} привод, {engine_type} двигатель",
            "Ищу {brand} {model} {year} года, {engine_type}, {gearbox_type}",
            "Хочу {brand} {model} {year} г.в., {drivetrain} привод, {engine_type} двигатель",
            "Продаю {brand} {model} {year} года, {gearbox_type} КПП, {drivetrain} привод"
        ]
        
        data = []
        brands = ['BMW', 'Toyota', 'Audi', 'Mercedes', 'Honda', 'Ford', 'Lexus', 'Tesla']
        models = ['X5', 'Camry', 'A4', 'C-Class', 'Civic', 'Focus', 'RX', 'Model 3']
        years = ['2018', '2019', '2020', '2021', '2022', '2023']
        
        for _ in range(num_samples):
            brand = random.choice(brands)
            model = random.choice(models)
            year = random.choice(years)
            engine_type = random.choice(self.characteristics['ENGINE_TYPE'])
            gearbox_type = random.choice(self.characteristics['GEARBOX_TYPE'])
            drivetrain = random.choice(self.characteristics['DRIVETRAIN'])
            
            template = random.choice(templates)
            text = template.format(
                brand=brand, model=model, year=year,
                engine_type=engine_type, gearbox_type=gearbox_type, drivetrain=drivetrain
            )
            
            entities = self.extract_entities_from_text(text, {
                'brand': brand, 'model': model, 'year': year,
                'engine_type': engine_type, 'gearbox_type': gearbox_type, 'drivetrain': drivetrain
            })
            
            data.append({"text": text, "entities": entities})
        
        print(f"✅ Сгенерировано {len(data)} примеров уровня 1")
        return data
    
    def generate_level2_data(self, num_samples: int = 1500) -> List[Dict]:
        """Уровень 2: Типы кузова и цвета"""
        print("📝 Генерация данных уровня 2: Типы кузова и цвета...")
        
        templates = [
            "Ищу {body_type} {brand} {model} {color} цвета",
            "Хочу {color} {body_type} {brand} {model}",
            "Продаю {brand} {model} {body_type}, {color} цвет",
            "Нужен {body_type} {brand} {model} {year} года, {color} цвет",
            "Куплю {color} {body_type} {brand} {model} {year} г.в.",
            "Ищу {brand} {model} {body_type} {year} года, {color} цвет",
            "Хочу {body_type} {brand} {model}, {color} цвет, {engine_type} двигатель",
            "Продаю {color} {body_type} {brand} {model}, {gearbox_type} КПП"
        ]
        
        data = []
        brands = ['BMW', 'Toyota', 'Audi', 'Mercedes', 'Honda', 'Ford', 'Lexus', 'Tesla']
        models = ['X5', 'Camry', 'A4', 'C-Class', 'Civic', 'Focus', 'RX', 'Model 3']
        years = ['2018', '2019', '2020', '2021', '2022', '2023']
        
        # Расширенные цвета
        colors = self.characteristics['CAR_COLOR']
        
        for _ in range(num_samples):
            brand = random.choice(brands)
            model = random.choice(models)
            year = random.choice(years)
            body_type = random.choice(self.characteristics['BODY_TYPE'])
            color = random.choice(colors)
            engine_type = random.choice(self.characteristics['ENGINE_TYPE'])
            gearbox_type = random.choice(self.characteristics['GEARBOX_TYPE'])
            
            template = random.choice(templates)
            text = template.format(
                brand=brand, model=model, year=year,
                body_type=body_type, color=color, engine_type=engine_type, gearbox_type=gearbox_type
            )
            
            entities = self.extract_entities_from_text(text, {
                'brand': brand, 'model': model, 'year': year,
                'body_type': body_type, 'color': color, 'engine_type': engine_type, 'gearbox_type': gearbox_type
            })
            
            data.append({"text": text, "entities": entities})
        
        print(f"✅ Сгенерировано {len(data)} примеров уровня 2")
        return data
    
    def generate_level3_data(self, num_samples: int = 1000) -> List[Dict]:
        """Уровень 3: Цены и пробег"""
        print("📝 Генерация данных уровня 3: Цены и пробег...")
        
        templates = [
            "Ищу {brand} {model} за {price} рублей",
            "Хочу {brand} {model} с пробегом {mileage} км",
            "Продаю {brand} {model} {year} года, пробег {mileage} км, цена {price} руб",
            "Нужен {brand} {model}, бюджет до {price} рублей",
            "Куплю {brand} {model} {year} года, пробег до {mileage} км",
            "Продам {brand} {model} {year} г.в., {mileage} км, {price} руб",
            "Ищу {brand} {model} {year} года за {price} рублей, пробег {mileage} км",
            "Хочу {brand} {model} в {city}, пробег до {mileage} км, бюджет {price} руб"
        ]
        
        data = []
        brands = ['BMW', 'Toyota', 'Audi', 'Mercedes', 'Honda', 'Ford', 'Lexus', 'Tesla']
        models = ['X5', 'Camry', 'A4', 'C-Class', 'Civic', 'Focus', 'RX', 'Model 3']
        years = ['2018', '2019', '2020', '2021', '2022', '2023']
        cities = self.characteristics['CITY']
        
        # Генерация цен
        prices = self.generate_price_variations()
        mileages = self.generate_mileage_variations()
        
        for _ in range(num_samples):
            brand = random.choice(brands)
            model = random.choice(models)
            year = random.choice(years)
            city = random.choice(cities)
            price = random.choice(prices)
            mileage = random.choice(mileages)
            
            template = random.choice(templates)
            text = template.format(
                brand=brand, model=model, year=year, city=city, price=price, mileage=mileage
            )
            
            entities = self.extract_entities_from_text(text, {
                'brand': brand, 'model': model, 'year': year, 'city': city, 'price': price, 'mileage': mileage
            })
            
            data.append({"text": text, "entities": entities})
        
        print(f"✅ Сгенерировано {len(data)} примеров уровня 3")
        return data
    
    def generate_level4_data(self, num_samples: int = 800) -> List[Dict]:
        """Уровень 4: Сложные комбинации всех характеристик"""
        print("📝 Генерация данных уровня 4: Сложные комбинации...")
        
        templates = [
            "Ищу {brand} {model} {year} года, {color} {body_type}, {engine_type} двигатель, {gearbox_type} КПП, {drivetrain} привод",
            "Хочу {brand} {model} {year} г.в., {color} цвет, {body_type}, пробег до {mileage} км, бюджет {price} руб",
            "Продаю {brand} {model} {year} года, {color} {body_type}, {engine_type}, {gearbox_type}, {drivetrain} привод, {mileage} км, {price} руб",
            "Нужен {brand} {model} {year}, {body_type}, {color} цвет, {engine_type} двигатель, в {city}",
            "Куплю {brand} {model} {year} года, {color} {body_type}, {engine_type}, {gearbox_type}, {drivetrain} привод, пробег {mileage} км",
            "Продам {brand} {model} {year} г.в., {color} цвет, {body_type}, {engine_type} двигатель, {gearbox_type} КПП, {drivetrain} привод, {mileage} км, {price} руб"
        ]
        
        data = []
        brands = ['BMW', 'Toyota', 'Audi', 'Mercedes', 'Honda', 'Ford', 'Lexus', 'Tesla']
        models = ['X5', 'Camry', 'A4', 'C-Class', 'Civic', 'Focus', 'RX', 'Model 3']
        years = ['2018', '2019', '2020', '2021', '2022', '2023']
        cities = self.characteristics['CITY']
        colors = self.characteristics['CAR_COLOR']
        
        prices = self.generate_price_variations()
        mileages = self.generate_mileage_variations()
        
        for _ in range(num_samples):
            brand = random.choice(brands)
            model = random.choice(models)
            year = random.choice(years)
            city = random.choice(cities)
            color = random.choice(colors)
            body_type = random.choice(self.characteristics['BODY_TYPE'])
            engine_type = random.choice(self.characteristics['ENGINE_TYPE'])
            gearbox_type = random.choice(self.characteristics['GEARBOX_TYPE'])
            drivetrain = random.choice(self.characteristics['DRIVETRAIN'])
            price = random.choice(prices)
            mileage = random.choice(mileages)
            
            template = random.choice(templates)
            text = template.format(
                brand=brand, model=model, year=year, city=city, color=color,
                body_type=body_type, engine_type=engine_type, gearbox_type=gearbox_type,
                drivetrain=drivetrain, price=price, mileage=mileage
            )
            
            entities = self.extract_entities_from_text(text, {
                'brand': brand, 'model': model, 'year': year, 'city': city, 'color': color,
                'body_type': body_type, 'engine_type': engine_type, 'gearbox_type': gearbox_type,
                'drivetrain': drivetrain, 'price': price, 'mileage': mileage
            })
            
            data.append({"text": text, "entities": entities})
        
        print(f"✅ Сгенерировано {len(data)} примеров уровня 4")
        return data
    
    def generate_level5_data(self, num_samples: int = 600) -> List[Dict]:
        """Уровень 5: Максимально сложные запросы с новыми характеристиками"""
        print("📝 Генерация данных уровня 5: Максимально сложные запросы...")
        
        templates = [
            "Ищу {brand} {model} {year} года, {color} {body_type}, {engine_type} двигатель, {gearbox_type} КПП, {drivetrain} привод, {doors} двери, {wheel_type} руль",
            "Хочу {brand} {model} {year} г.в., {color} цвет, {body_type}, пробег до {mileage} км, {owners} владелец, в {city}",
            "Продаю {brand} {model} {year} года, {color} {body_type}, {engine_type}, {gearbox_type}, {drivetrain} привод, {mileage} км, {price} руб, {doors} двери",
            "Нужен {brand} {model} {year}, {body_type}, {color} цвет, {engine_type} двигатель, {gearbox_type} КПП, {wheel_type} руль, в {city}",
            "Куплю {brand} {model} {year} года, {color} {body_type}, {engine_type}, {gearbox_type}, {drivetrain} привод, пробег {mileage} км, {owners} владелец",
            "Продам {brand} {model} {year} г.в., {color} цвет, {body_type}, {engine_type} двигатель, {gearbox_type} КПП, {drivetrain} привод, {mileage} км, {price} руб, {doors} двери, {wheel_type} руль"
        ]
        
        data = []
        brands = ['BMW', 'Toyota', 'Audi', 'Mercedes', 'Honda', 'Ford', 'Lexus', 'Tesla', 'Hyundai', 'Kia', 'Skoda', 'Haval']
        models = ['X5', 'Camry', 'A4', 'C-Class', 'Civic', 'Focus', 'RX', 'Model 3', 'Solaris', 'Rio', 'Octavia', 'H6']
        years = list(range(2015, 2024))
        cities = self.characteristics['CITY']
        colors = self.characteristics['CAR_COLOR']
        
        prices = self.generate_price_variations()
        mileages = self.generate_mileage_variations()
        
        for _ in range(num_samples):
            brand = random.choice(brands)
            model = random.choice(models)
            year = random.choice(years)
            city = random.choice(cities)
            color = random.choice(colors)
            body_type = random.choice(self.characteristics['BODY_TYPE'])
            engine_type = random.choice(self.characteristics['ENGINE_TYPE'])
            gearbox_type = random.choice(self.characteristics['GEARBOX_TYPE'])
            drivetrain = random.choice(self.characteristics['DRIVETRAIN'])
            doors = random.choice(self.characteristics['DOORS'])
            wheel_type = random.choice(self.characteristics['WHEEL_TYPE'])
            owners = random.choice(self.characteristics['OWNERS'])
            price = random.choice(prices)
            mileage = random.choice(mileages)
            
            template = random.choice(templates)
            text = template.format(
                brand=brand, model=model, year=year, city=city, color=color,
                body_type=body_type, engine_type=engine_type, gearbox_type=gearbox_type,
                drivetrain=drivetrain, doors=doors, wheel_type=wheel_type, owners=owners,
                price=price, mileage=mileage
            )
            
            entities = self.extract_entities_from_text(text, {
                'brand': brand, 'model': model, 'year': year, 'city': city, 'color': color,
                'body_type': body_type, 'engine_type': engine_type, 'gearbox_type': gearbox_type,
                'drivetrain': drivetrain, 'doors': doors, 'wheel_type': wheel_type, 'owners': owners,
                'price': price, 'mileage': mileage
            })
            
            data.append({"text": text, "entities": entities})
        
        print(f"✅ Сгенерировано {len(data)} примеров уровня 5")
        return data
    
    def generate_price_variations(self) -> List[str]:
        """Генерация вариаций цен"""
        prices = []
        
        # Простые цены
        for i in range(500, 10000, 500):
            prices.append(f"{i} тысяч рублей")
            prices.append(f"{i} тыс руб")
            prices.append(f"{i}к руб")
        
        # Цены в миллионах
        for i in range(1, 10):
            prices.append(f"{i} млн рублей")
            prices.append(f"{i} миллион руб")
            prices.append(f"{i}млн руб")
        
        # Диапазоны цен
        for i in range(1, 5):
            for j in range(i+1, i+3):
                prices.append(f"{i}-{j} млн рублей")
                prices.append(f"от {i} до {j} млн руб")
        
        return prices
    
    def generate_mileage_variations(self) -> List[str]:
        """Генерация вариаций пробега"""
        mileages = []
        
        # Простой пробег
        for i in range(10, 300, 10):
            mileages.append(f"{i} тысяч км")
            mileages.append(f"{i} тыс км")
            mileages.append(f"{i}к км")
            mileages.append(f"{i} тысяч")
            mileages.append(f"{i} тыс")
            mileages.append(f"{i}к")
        
        # Диапазоны пробега
        for i in range(50, 200, 25):
            for j in range(i+50, i+100, 25):
                mileages.append(f"{i}-{j} тысяч км")
                mileages.append(f"от {i} до {j} тыс км")
        
        return mileages
    
    def extract_entities_from_text(self, text: str, entities_dict: Dict[str, str]) -> List[Dict]:
        """Извлечение сущностей из текста"""
        entities = []
        
        for entity_type, entity_value in entities_dict.items():
            if entity_value and entity_value in text:
                start = text.find(entity_value)
                if start != -1:
                    entities.append({
                        "start": start,
                        "end": start + len(entity_value),
                        "label": entity_type.upper()
                    })
        
        return entities
    
    def create_characteristics_dataset(self, data: List[Dict]) -> 'CharacteristicsDataset':
        """Создание датасета для характеристик"""
        return CharacteristicsDataset(data, self.tokenizer)
    
    def train_level(self, level_name: str, training_data: List[Dict], 
                   epochs: int, batch_size: int, learning_rate: float):
        """Обучение на одном уровне"""
        print(f"\n🚀 ОБУЧЕНИЕ {level_name.upper()}")
        print("=" * 50)
        
        # Создание датасета
        dataset = self.create_characteristics_dataset(training_data)
        train_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
        # Оптимизатор
        optimizer = AdamW(self.model.parameters(), lr=learning_rate)
        
        # Устройство
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(device)
        
        print(f"📊 Параметры обучения {level_name}:")
        print(f"   Epochs: {epochs}")
        print(f"   Batch size: {batch_size}")
        print(f"   Learning rate: {learning_rate}")
        print(f"   Device: {device}")
        print(f"   Примеров: {len(training_data)}")
        
        # Обучение
        self.model.train()
        for epoch in range(epochs):
            total_loss = 0
            progress_bar = tqdm(train_loader, desc=f"{level_name} Epoch {epoch+1}/{epochs}")
            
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
            
            avg_loss = total_loss / len(train_loader)
            print(f"📈 {level_name} Epoch {epoch+1}: Loss: {avg_loss:.4f}")
        
        print(f"✅ {level_name} обучение завершено!")
    
    def run_multi_level_training(self):
        """Запуск многоуровневого обучения"""
        print("🚀 ЗАПУСК МНОГОУРОВНЕВОГО ОБУЧЕНИЯ ХАРАКТЕРИСТИК")
        print("=" * 60)
        
        # Генерация данных для всех уровней
        level1_data = self.generate_level1_data(2000)
        level2_data = self.generate_level2_data(1500)
        level3_data = self.generate_level3_data(1000)
        level4_data = self.generate_level4_data(800)
        level5_data = self.generate_level5_data(600)
        
        # Сохранение данных
        with open("level1_characteristics.json", "w", encoding="utf-8") as f:
            json.dump(level1_data, f, ensure_ascii=False, indent=2)
        with open("level2_characteristics.json", "w", encoding="utf-8") as f:
            json.dump(level2_data, f, ensure_ascii=False, indent=2)
        with open("level3_characteristics.json", "w", encoding="utf-8") as f:
            json.dump(level3_data, f, ensure_ascii=False, indent=2)
        with open("level4_characteristics.json", "w", encoding="utf-8") as f:
            json.dump(level4_data, f, ensure_ascii=False, indent=2)
        with open("level5_characteristics.json", "w", encoding="utf-8") as f:
            json.dump(level5_data, f, ensure_ascii=False, indent=2)
        
        # Обучение по уровням
        self.train_level("Уровень 1: Двигатель, КПП, Привод", level1_data, epochs=3, batch_size=8, learning_rate=5e-5)
        self.train_level("Уровень 2: Кузов, Цвет", level2_data, epochs=3, batch_size=8, learning_rate=3e-5)
        self.train_level("Уровень 3: Цены, Пробег", level3_data, epochs=3, batch_size=6, learning_rate=2e-5)
        self.train_level("Уровень 4: Все характеристики", level4_data, epochs=5, batch_size=4, learning_rate=1e-5)
        self.train_level("Уровень 5: Максимально сложные запросы", level5_data, epochs=7, batch_size=4, learning_rate=5e-6)
        
        # Сохранение финальной модели
        self.save_characteristics_model("./characteristics-car-ner-model")
        
        print(f"\n✅ МНОГОУРОВНЕВОЕ ОБУЧЕНИЕ ЗАВЕРШЕНО!")
        print("=" * 60)
        print(f"📊 ИТОГОВАЯ СТАТИСТИКА:")
        print(f"   Уровень 1: {len(level1_data)} примеров")
        print(f"   Уровень 2: {len(level2_data)} примеров")
        print(f"   Уровень 3: {len(level3_data)} примеров")
        print(f"   Уровень 4: {len(level4_data)} примеров")
        print(f"   Уровень 5: {len(level5_data)} примеров")
        print(f"   ВСЕГО: {len(level1_data) + len(level2_data) + len(level3_data) + len(level4_data) + len(level5_data)} примеров")
        print(f"   Характеристик: {len(self.characteristics)} типов")
        print(f"   Токенов в словаре: {len(self.tokenizer)}")
        print("=" * 60)
    
    def save_characteristics_model(self, output_path: str):
        """Сохранение модели характеристик"""
        print(f"💾 Сохранение модели характеристик в {output_path}...")
        
        # Сохранение модели
        self.model.save_pretrained(output_path)
        
        # Сохранение токенизатора
        self.tokenizer.save_pretrained(output_path)
        
        print(f"✅ Модель характеристик сохранена в {output_path}")

class CharacteristicsDataset(Dataset):
    """Датасет для обучения характеристик"""
    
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
        # Маппинг типов сущностей к ID (расширенный)
        entity_type_to_id = {
            'CAR_BRAND': 1, 'CAR_MODEL': 2, 'CAR_YEAR': 3, 'YEAR': 3,
            'ENGINE_TYPE': 4, 'GEARBOX_TYPE': 5, 'DRIVETRAIN': 6,
            'BODY_TYPE': 7, 'CAR_COLOR': 8, 'CITY': 9, 'LOCATION': 9,
            'PRICE': 10, 'MILEAGE': 11, 'DOORS': 12,
            'WHEEL_TYPE': 13, 'OWNERS': 14, 'CONDITION': 15,
            'OPTIONS': 16, 'FUEL_TYPE': 17, 'CAR_FEATURES': 18,
            'SERVICE_HISTORY': 19
        }
        
        # Инициализация меток (все O)
        labels = [0] * self.max_length  # 0 = O (не сущность)
        
        # Разметка сущностей
        for entity in entities:
            start_char = entity['start']
            end_char = entity['end']
            entity_type = entity['label']
            
            if entity_type in entity_type_to_id:
                entity_id = entity_type_to_id[entity_type]
                
                # Поиск соответствующих токенов
                for i in range(len(encoding.tokens())):
                    if i >= self.max_length:
                        break
                        
                    try:
                        token_start = encoding.token_to_chars(i)[0] if encoding.token_to_chars(i) else 0
                        token_end = encoding.token_to_chars(i)[1] if encoding.token_to_chars(i) else 0
                        
                        if token_start <= start_char < token_end:
                            labels[i] = entity_id  # B-{entity_type}
                        elif start_char < token_start < end_char:
                            labels[i] = entity_id + 100  # I-{entity_type} (смещение для I-меток)
                    except:
                        continue
        
        return labels

def test_characteristics_model():
    """Тестирование модели характеристик"""
    print("\n🧪 ТЕСТ МОДЕЛИ ХАРАКТЕРИСТИК")
    print("=" * 50)
    
    try:
        # Загрузка модели характеристик
        model = AutoModelForTokenClassification.from_pretrained("./characteristics-car-ner-model")
        tokenizer = AutoTokenizer.from_pretrained("./characteristics-car-ner-model")
        
        # Тестовые запросы
        test_queries = [
            "Ищу BMW X5 с бензиновым двигателем и автоматом",
            "Хочу Toyota Camry седан красного цвета",
            "Продаю Audi A4 2022 года, пробег 50 тысяч км, цена 2 млн рублей",
            "Нужен Mercedes C-Class с дизельным двигателем, полный привод",
            "Куплю Honda Civic хэтчбек синего цвета, механика",
            "Продам Lexus RX кроссовер белого цвета, гибрид, автомат, 4WD",
            "Ищу Tesla Model 3 электрический седан в Москве за 3 млн",
            "Хочу Ford Focus универсал серого цвета, пробег до 100к км"
        ]
        
        print(f"📝 Тестирование на {len(test_queries)} запросах...")
        
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model.to(device)
        model.eval()
        
        for i, query in enumerate(test_queries, 1):
            print(f"\n🔍 ТЕСТ {i}: {query}")
            print("-" * 40)
            
            # Токенизация
            inputs = tokenizer(query, return_tensors="pt", padding=True, truncation=True)
            inputs = {k: v.to(device) for k, v in inputs.items()}
            
            # Предсказание
            with torch.no_grad():
                outputs = model(**inputs)
                predictions = torch.nn.functional.softmax(outputs.logits, dim=-1)
                predicted_labels = torch.argmax(predictions, dim=-1)
            
            # Обработка результатов
            tokens = tokenizer.convert_ids_to_tokens(inputs['input_ids'][0])
            labels = predicted_labels[0].tolist()
            
            print(f"🎯 Токены: {tokens[:15]}...")  # Первые 15 токенов
            print(f"🏷️ Метки: {labels[:15]}...")  # Первые 15 меток
            print(f"📈 Уверенность: {float(torch.max(predictions).item()):.3f}")
        
        print(f"\n✅ ТЕСТ МОДЕЛИ ХАРАКТЕРИСТИК ЗАВЕРШЕН!")
        
    except Exception as e:
        print(f"❌ Ошибка при тестировании: {e}")

def main():
    """Основная функция"""
    # Инициализация тренера характеристик
    trainer = AdvancedCharacteristicsTrainer("./production-car-ner-model")
    
    # Запуск многоуровневого обучения
    trainer.run_multi_level_training()
    
    # Тестирование модели характеристик
    test_characteristics_model()
    
    print("\n🎉 ОБУЧЕНИЕ ХАРАКТЕРИСТИК ЗАВЕРШЕНО!")
    print("📁 Модель характеристик сохранена в: ./characteristics-car-ner-model")

if __name__ == "__main__":
    main()
