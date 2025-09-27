#!/usr/bin/env python3
"""
Генератор синтетических данных для обучения автомобильной NER модели
"""

import json
import random
from typing import List, Dict, Any, Tuple
from dataclasses import dataclass

@dataclass
class Entity:
    start: int
    end: int
    label: str
    text: str

class CarNERDataGenerator:
    def __init__(self, unique_values_path: str):
        self.load_unique_values(unique_values_path)
        self.setup_templates()
        self.setup_entity_patterns()
        
    def load_unique_values(self, path: str):
        """Загрузка словаря уникальных значений"""
        with open(path, 'r', encoding='utf-8') as f:
            self.unique_values = json.load(f)
        
        # Очистка и нормализация данных
        self.brands = [str(brand).strip() for brand in self.unique_values.get('CAR_BRAND', []) if brand]
        self.models = [str(model).strip() for model in self.unique_values.get('CAR_MODEL', []) if model]
        self.colors = [str(color).strip() for color in self.unique_values.get('CAR_COLOR', []) if color]
        self.body_types = [str(body).strip() for body in self.unique_values.get('BODY_TYPE', []) if body]
        self.transmissions = [str(trans).strip() for trans in self.unique_values.get('GEARBOX_TYPE', []) if trans]
        self.fuel_types = [str(fuel).strip() for fuel in self.unique_values.get('FUEL_TYPE', []) if fuel]
        self.engine_types = [str(engine).strip() for engine in self.unique_values.get('ENGINE_TYPE', []) if engine]
        self.drivetrains = [str(drive).strip() for drive in self.unique_values.get('DRIVETRAIN', []) if drive]
        
        # Дополнительные данные
        self.cities = ['Москва', 'Санкт-Петербург', 'Новосибирск', 'Екатеринбург', 'Казань', 'Нижний Новгород', 'Челябинск', 'Самара', 'Омск', 'Ростов-на-Дону']
        self.conditions = ['отличное', 'хорошее', 'удовлетворительное', 'новое', 'б/у']
        
    def setup_templates(self):
        """Настройка шаблонов для генерации текстов"""
        self.templates = [
            # Поиск автомобилей
            "Ищу {brand} {model} {year} года в {city}",
            "Нужен {color} {brand} {model} с {transmission} КПП",
            "Хочу купить {brand} {model} за {price} рублей",
            "Ищу {brand} {model} {year} г.в. с {drivetrain} приводом",
            "Нужен {body_type} {brand} {model} с пробегом до {mileage} км",
            "Ищу {brand} {model} с {engine_type} двигателем",
            "Хочу {brand} {model} {year} года, состояние {condition}",
            "Нужен {brand} {model} в {city}, бюджет до {price} рублей",
            
            # Продажа автомобилей
            "Продаю {brand} {model} {year} года, пробег {mileage} км",
            "Продается {color} {brand} {model} с {transmission} коробкой",
            "Продаю {brand} {model} за {price} рублей, состояние {condition}",
            "Продается {brand} {model} {year} г.в., {drivetrain} привод",
            "Продаю {body_type} {brand} {model}, пробег {mileage} тысяч км",
            "Продается {brand} {model} с {engine_type} двигателем",
            "Продаю {brand} {model} в {city}, цена {price} рублей",
            "Продается {brand} {model} {year} года, {condition} состояние",
            
            # Сложные запросы
            "Ищу {brand} {model} {year}-{year2} года с пробегом {mileage}-{mileage2} тыс км за {price}-{price2} млн рублей",
            "Нужен {color} {body_type} {brand} {model} с {transmission} и {drivetrain} приводом",
            "Хочу купить {brand} {model} {year} года в {city}, пробег до {mileage}к, бюджет {price}-{price2} млн",
            "Продаю {brand} {model} {year} г.в., {color}, {transmission}, пробег {mileage}к, цена {price} т.р.",
            "Ищу {brand} {model} с {engine_type} двигателем, {transmission} КПП, {drivetrain} привод",
            "Нужен {brand} {model} {year} года, состояние {condition}, пробег {mileage} тысяч км",
            "Продается {brand} {model} в {city}, {color}, {body_type}, {transmission}, {price} рублей",
            "Ищу {brand} {model} {year}-{year2} г.в., {color}, пробег {mileage}-{mileage2}к, до {price} млн",
            
            # Запросы с диапазонами
            "Ищу автомобиль {year}-{year2} года выпуска с пробегом от {mileage} до {mileage2} тысяч км",
            "Нужен {brand} {model} за {price}-{price2} миллионов рублей",
            "Продаю {brand} {model} {year}-{year2} г.в., пробег {mileage}-{mileage2}к, цена {price}-{price2} млн",
            "Ищу {color} {body_type} от {year} до {year2} года, бюджет {price}-{price2} млн рублей",
            
            # Запросы с дополнительными характеристиками
            "Ищу {brand} {model} с {engine_type} двигателем {engine_size} литра",
            "Нужен {brand} {model} {year} года, {doors} двери, {transmission} КПП",
            "Продаю {brand} {model} с {drivetrain} приводом, {engine_type} двигатель",
            "Ищу {brand} {model} {year} г.в., {color}, {body_type}, {transmission}, {drivetrain}",
        ]
        
    def setup_entity_patterns(self):
        """Настройка паттернов для извлечения сущностей"""
        self.entity_patterns = {
            'CAR_BRAND': r'\b({})\b',
            'CAR_MODEL': r'\b({})\b', 
            'CAR_COLOR': r'\b({})\b',
            'BODY_TYPE': r'\b({})\b',
            'GEARBOX_TYPE': r'\b({})\b',
            'FUEL_TYPE': r'\b({})\b',
            'ENGINE_TYPE': r'\b({})\b',
            'DRIVETRAIN': r'\b({})\b',
            'CAR_YEAR': r'\b(19|20)\d{{2}}\b',
            'MILEAGE': r'\b(\d+)\s*(?:тыс|км|к|тысяч)\b',
            'PRICE': r'\b(\d+[.,]?\d*)\s*(?:млн|тыс|т\.?р?|руб)\b',
            'LOCATION': r'\b({})\b'
        }
        
    def generate_sample(self) -> Dict[str, Any]:
        """Генерация одного примера"""
        template = random.choice(self.templates)
        
        # Заполнение шаблона случайными значениями
        values = {
            'brand': random.choice(self.brands) if self.brands else 'BMW',
            'model': random.choice(self.models) if self.models else 'X5',
            'color': random.choice(self.colors) if self.colors else 'красный',
            'body_type': random.choice(self.body_types) if self.body_types else 'седан',
            'transmission': random.choice(self.transmissions) if self.transmissions else 'автомат',
            'fuel_type': random.choice(self.fuel_types) if self.fuel_types else 'бензин',
            'engine_type': random.choice(self.engine_types) if self.engine_types else 'дизельный',
            'drivetrain': random.choice(self.drivetrains) if self.drivetrains else 'полный',
            'year': random.randint(2000, 2024),
            'year2': random.randint(2020, 2024),
            'mileage': random.randint(10, 200),
            'mileage2': random.randint(50, 300),
            'price': random.randint(500, 5000),
            'price2': random.randint(1000, 10000),
            'city': random.choice(self.cities),
            'condition': random.choice(self.conditions),
            'doors': random.choice(['3', '4', '5']),
            'engine_size': random.choice(['1.6', '2.0', '2.5', '3.0', '4.0'])
        }
        
        # Генерация текста
        text = template.format(**values)
        
        # Извлечение сущностей
        entities = self.extract_entities_from_text(text, values)
        
        return {
            'text': text,
            'entities': entities
        }
        
    def extract_entities_from_text(self, text: str, values: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Извлечение сущностей из сгенерированного текста"""
        entities = []
        
        # Поиск брендов
        for brand in self.brands:
            if brand in text:
                start = text.find(brand)
                entities.append({
                    'start': start,
                    'end': start + len(brand),
                    'label': 'CAR_BRAND',
                    'text': brand
                })
        
        # Поиск моделей
        for model in self.models:
            if model in text:
                start = text.find(model)
                entities.append({
                    'start': start,
                    'end': start + len(model),
                    'label': 'CAR_MODEL',
                    'text': model
                })
        
        # Поиск цветов
        for color in self.colors:
            if color in text:
                start = text.find(color)
                entities.append({
                    'start': start,
                    'end': start + len(color),
                    'label': 'CAR_COLOR',
                    'text': color
                })
        
        # Поиск типов кузова
        for body_type in self.body_types:
            if body_type in text:
                start = text.find(body_type)
                entities.append({
                    'start': start,
                    'end': start + len(body_type),
                    'label': 'BODY_TYPE',
                    'text': body_type
                })
        
        # Поиск коробок передач
        for transmission in self.transmissions:
            if transmission in text:
                start = text.find(transmission)
                entities.append({
                    'start': start,
                    'end': start + len(transmission),
                    'label': 'GEARBOX_TYPE',
                    'text': transmission
                })
        
        # Поиск типов двигателя
        for engine_type in self.engine_types:
            if engine_type in text:
                start = text.find(engine_type)
                entities.append({
                    'start': start,
                    'end': start + len(engine_type),
                    'label': 'ENGINE_TYPE',
                    'text': engine_type
                })
        
        # Поиск приводов
        for drivetrain in self.drivetrains:
            if drivetrain in text:
                start = text.find(drivetrain)
                entities.append({
                    'start': start,
                    'end': start + len(drivetrain),
                    'label': 'DRIVETRAIN',
                    'text': drivetrain
                })
        
        # Поиск годов
        import re
        year_pattern = r'\b(19|20)\d{2}\b'
        for match in re.finditer(year_pattern, text):
            entities.append({
                'start': match.start(),
                'end': match.end(),
                'label': 'CAR_YEAR',
                'text': match.group()
            })
        
        # Поиск пробега
        mileage_pattern = r'\b(\d+)\s*(?:тыс|км|к|тысяч)\b'
        for match in re.finditer(mileage_pattern, text):
            entities.append({
                'start': match.start(),
                'end': match.end(),
                'label': 'MILEAGE',
                'text': match.group()
            })
        
        # Поиск цен
        price_pattern = r'\b(\d+[.,]?\d*)\s*(?:млн|тыс|т\.?р?|руб)\b'
        for match in re.finditer(price_pattern, text):
            entities.append({
                'start': match.start(),
                'end': match.end(),
                'label': 'PRICE',
                'text': match.group()
            })
        
        # Поиск городов
        for city in self.cities:
            if city in text:
                start = text.find(city)
                entities.append({
                    'start': start,
                    'end': start + len(city),
                    'label': 'LOCATION',
                    'text': city
                })
        
        # Удаление дубликатов и сортировка
        entities = self.remove_overlapping_entities(entities)
        entities.sort(key=lambda x: x['start'])
        
        return entities
        
    def remove_overlapping_entities(self, entities: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Удаление перекрывающихся сущностей"""
        if not entities:
            return entities
            
        # Сортируем по начальной позиции
        entities.sort(key=lambda x: x['start'])
        
        filtered = [entities[0]]
        for entity in entities[1:]:
            # Проверяем перекрытие с последней добавленной сущностью
            last_entity = filtered[-1]
            if entity['start'] >= last_entity['end']:
                filtered.append(entity)
            elif entity['end'] <= last_entity['end']:
                # Текущая сущность полностью внутри последней
                continue
            else:
                # Частичное перекрытие - выбираем более длинную
                if len(entity['text']) > len(last_entity['text']):
                    filtered[-1] = entity
                    
        return filtered
        
    def generate_dataset(self, num_samples: int = 10000) -> List[Dict[str, Any]]:
        """Генерация датасета"""
        dataset = []
        
        print(f"Генерация {num_samples} примеров...")
        for i in range(num_samples):
            if (i + 1) % 1000 == 0:
                print(f"Сгенерировано {i + 1}/{num_samples} примеров")
                
            sample = self.generate_sample()
            dataset.append(sample)
            
        return dataset
        
    def save_dataset(self, dataset: List[Dict[str, Any]], output_path: str):
        """Сохранение датасета в файл"""
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(dataset, f, ensure_ascii=False, indent=2)
        print(f"Датасет сохранен в {output_path}")
        
    def create_train_val_split(self, dataset: List[Dict[str, Any]], val_ratio: float = 0.2):
        """Разделение на train/validation"""
        random.shuffle(dataset)
        val_size = int(len(dataset) * val_ratio)
        
        val_dataset = dataset[:val_size]
        train_dataset = dataset[val_size:]
        
        return train_dataset, val_dataset

def main():
    """Основная функция для генерации данных"""
    generator = CarNERDataGenerator("unique_values_final.json")
    
    # Генерация датасета
    print("🚀 Генерация синтетических данных для обучения автомобильной NER модели")
    print("="*70)
    
    # Генерируем основной датасет
    dataset = generator.generate_dataset(num_samples=20000)
    
    # Разделяем на train/validation
    train_dataset, val_dataset = generator.create_train_val_split(dataset, val_ratio=0.2)
    
    # Сохраняем датасеты
    generator.save_dataset(train_dataset, "car_ner_train.json")
    generator.save_dataset(val_dataset, "car_ner_val.json")
    
    # Генерируем тестовый датасет
    test_dataset = generator.generate_dataset(num_samples=2000)
    generator.save_dataset(test_dataset, "car_ner_test.json")
    
    print("\n📊 Статистика сгенерированных данных:")
    print(f"   Обучающий набор: {len(train_dataset)} примеров")
    print(f"   Валидационный набор: {len(val_dataset)} примеров")
    print(f"   Тестовый набор: {len(test_dataset)} примеров")
    print(f"   Всего: {len(dataset) + len(test_dataset)} примеров")
    
    # Анализ распределения сущностей
    all_entities = []
    for sample in dataset:
        all_entities.extend(sample['entities'])
    
    entity_counts = {}
    for entity in all_entities:
        label = entity['label']
        entity_counts[label] = entity_counts.get(label, 0) + 1
    
    print("\n🏷️  Распределение сущностей:")
    for label, count in sorted(entity_counts.items(), key=lambda x: x[1], reverse=True):
        print(f"   {label}: {count} раз")
    
    print("\n✅ Генерация данных завершена!")

if __name__ == "__main__":
    main()
