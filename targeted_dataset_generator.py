#!/usr/bin/env python3
"""
Создание целевого датасета для дообучения модели на проблемных случаях
"""

import json
import random
from typing import List, Dict, Any

class TargetedDatasetGenerator:
    """Генератор целевых данных для дообучения модели"""
    
    def __init__(self):
        self.setup_problematic_cases()
        self.setup_corrections()
        
    def setup_problematic_cases(self):
        """Настройка проблемных случаев для исправления"""
        self.problematic_cases = [
            # Проблема: частичные бренды
            {
                "text": "Ищу BMW X5 2022 года",
                "current_ml": {"CAR_BRAND": ["bmw"]},
                "target": {"CAR_BRAND": ["BMW"], "CAR_MODEL": ["X5"], "CAR_YEAR": ["2022"]},
                "entities": [
                    {"start": 4, "end": 7, "label": "CAR_BRAND"},
                    {"start": 8, "end": 10, "label": "CAR_MODEL"},
                    {"start": 11, "end": 15, "label": "CAR_YEAR"}
                ]
            },
            {
                "text": "Продаю Toyota Camry красного цвета",
                "current_ml": {"CAR_BRAND": ["toyo"]},
                "target": {"CAR_BRAND": ["Toyota"], "CAR_MODEL": ["Camry"], "CAR_COLOR": ["красного"]},
                "entities": [
                    {"start": 8, "end": 14, "label": "CAR_BRAND"},
                    {"start": 15, "end": 20, "label": "CAR_MODEL"},
                    {"start": 21, "end": 29, "label": "CAR_COLOR"}
                ]
            },
            {
                "text": "Нужен Audi A4 с автоматом",
                "current_ml": {"CAR_BRAND": ["aud"]},
                "target": {"CAR_BRAND": ["Audi"], "CAR_MODEL": ["A4"], "GEARBOX_TYPE": ["автоматом"]},
                "entities": [
                    {"start": 7, "end": 11, "label": "CAR_BRAND"},
                    {"start": 12, "end": 14, "label": "CAR_MODEL"},
                    {"start": 18, "end": 26, "label": "GEARBOX_TYPE"}
                ]
            },
            {
                "text": "Ищу Volkswagen Golf с дизельным двигателем",
                "current_ml": {"CAR_BRAND": ["volks"]},
                "target": {"CAR_BRAND": ["Volkswagen"], "CAR_MODEL": ["Golf"], "ENGINE_TYPE": ["дизельным"]},
                "entities": [
                    {"start": 4, "end": 14, "label": "CAR_BRAND"},
                    {"start": 15, "end": 19, "label": "CAR_MODEL"},
                    {"start": 24, "end": 33, "label": "ENGINE_TYPE"}
                ]
            },
            
            # Проблема: слияние сущностей
            {
                "text": "BMW X5 2022-2024 года",
                "current_ml": {"CAR_MODEL": ["X5 2022-2024"]},
                "target": {"CAR_BRAND": ["BMW"], "CAR_MODEL": ["X5"], "CAR_YEAR": ["2022", "2024"]},
                "entities": [
                    {"start": 0, "end": 3, "label": "CAR_BRAND"},
                    {"start": 4, "end": 6, "label": "CAR_MODEL"},
                    {"start": 7, "end": 11, "label": "CAR_YEAR"},
                    {"start": 12, "end": 16, "label": "CAR_YEAR"}
                ]
            },
            {
                "text": "Toyota Camry 2019 года",
                "current_ml": {"CAR_MODEL": ["Camry 2019"]},
                "target": {"CAR_BRAND": ["Toyota"], "CAR_MODEL": ["Camry"], "CAR_YEAR": ["2019"]},
                "entities": [
                    {"start": 0, "end": 6, "label": "CAR_BRAND"},
                    {"start": 7, "end": 12, "label": "CAR_MODEL"},
                    {"start": 13, "end": 17, "label": "CAR_YEAR"}
                ]
            },
            
            # Проблема: неправильная токенизация пробега
            {
                "text": "пробег 80 тысяч километров",
                "current_ml": {"MILEAGE": ["80тысяч"]},
                "target": {"MILEAGE": ["80 тысяч"]},
                "entities": [
                    {"start": 7, "end": 16, "label": "MILEAGE"}
                ]
            },
            {
                "text": "пробег до 50к",
                "current_ml": {"MILEAGE": ["50к"]},
                "target": {"MILEAGE": ["50к"]},
                "entities": [
                    {"start": 10, "end": 13, "label": "MILEAGE"}
                ]
            },
            
            # Проблема: неправильная токенизация цен
            {
                "text": "за 3-5 млн рублей",
                "current_ml": {"PRICE": ["5"]},
                "target": {"PRICE": ["3-5 млн"]},
                "entities": [
                    {"start": 3, "end": 10, "label": "PRICE"}
                ]
            },
            {
                "text": "бюджет 1.5-2 млн",
                "current_ml": {"PRICE": ["2"]},
                "target": {"PRICE": ["1.5-2 млн"]},
                "entities": [
                    {"start": 7, "end": 15, "label": "PRICE"}
                ]
            }
        ]
        
    def setup_corrections(self):
        """Настройка исправлений для проблемных случаев"""
        self.corrections = {
            "partial_brands": {
                "bmw": "BMW", "toyo": "Toyota", "aud": "Audi", 
                "volks": "Volkswagen", "merc": "Mercedes", "hond": "Honda",
                "ford": "Ford", "lex": "Lexus", "tesl": "Tesla",
                "niss": "Nissan", "hyun": "Hyundai", "kia": "Kia"
            },
            "merged_entities": {
                "X5 2022-2024": ["X5", "2022", "2024"],
                "Camry 2019": ["Camry", "2019"],
                "80тысяч": ["80 тысяч"],
                "50к": ["50к"]
            },
            "price_normalization": {
                "3-5 млн": "3-5 млн рублей",
                "1.5-2 млн": "1.5-2 млн рублей"
            }
        }
    
    def generate_targeted_examples(self, num_examples: int = 1000) -> List[Dict[str, Any]]:
        """Генерация целевых примеров для дообучения"""
        examples = []
        
        # Базовые шаблоны для генерации
        templates = [
            "Ищу {brand} {model} {year} года",
            "Продаю {brand} {model} {color} цвета",
            "Нужен {brand} {model} с {transmission}",
            "Ищу {brand} {model} с {engine_type} двигателем",
            "Продается {brand} {model} {year} г.в.",
            "Хочу купить {brand} {model} за {price}",
            "Нужен {color} {brand} {model} с пробегом {mileage}",
            "Ищу {brand} {model} {year}-{year2} года",
            "Продаю {brand} {model} в {location}",
            "Нужен {brand} {model} с {drivetrain} приводом"
        ]
        
        # Словари для заполнения
        brands = ["BMW", "Toyota", "Audi", "Volkswagen", "Mercedes", "Honda", "Ford", "Lexus", "Tesla", "Nissan"]
        models = ["X5", "Camry", "A4", "Golf", "Civic", "Focus", "RX", "Model 3", "Altima", "Elantra"]
        colors = ["красного", "синего", "белого", "черного", "серого", "зеленого"]
        transmissions = ["автоматом", "механикой", "роботом", "вариатором"]
        engine_types = ["дизельным", "бензиновым", "электрическим", "гибридным"]
        years = ["2018", "2019", "2020", "2021", "2022", "2023", "2024"]
        prices = ["1.5 млн", "2 млн", "3 млн", "4 млн", "5 млн"]
        mileages = ["50к", "80к", "100к", "120к", "150к"]
        locations = ["Москве", "Санкт-Петербурге", "Казани", "Екатеринбурге"]
        drivetrains = ["полным", "передним", "задним"]
        
        for i in range(num_examples):
            template = random.choice(templates)
            
            # Заполнение шаблона
            values = {
                'brand': random.choice(brands),
                'model': random.choice(models),
                'color': random.choice(colors),
                'transmission': random.choice(transmissions),
                'engine_type': random.choice(engine_types),
                'year': random.choice(years),
                'year2': random.choice(years),
                'price': random.choice(prices),
                'mileage': random.choice(mileages),
                'location': random.choice(locations),
                'drivetrain': random.choice(drivetrains)
            }
            
            text = template.format(**values)
            
            # Генерация правильных сущностей
            entities = self.generate_correct_entities(text, template, values)
            
            example = {
                "text": text,
                "entities": entities
            }
            
            examples.append(example)
        
        return examples
    
    def generate_correct_entities(self, text: str, template: str, values: Dict[str, str]) -> List[Dict[str, Any]]:
        """Генерация правильных сущностей для текста"""
        entities = []
        
        # Поиск брендов
        for brand in values.get('brand', '').split():
            if brand in text:
                start = text.find(brand)
                entities.append({
                    "start": start,
                    "end": start + len(brand),
                    "label": "CAR_BRAND"
                })
        
        # Поиск моделей
        for model in values.get('model', '').split():
            if model in text:
                start = text.find(model)
                entities.append({
                    "start": start,
                    "end": start + len(model),
                    "label": "CAR_MODEL"
                })
        
        # Поиск цветов
        if 'color' in values and values['color'] in text:
            color = values['color']
            start = text.find(color)
            entities.append({
                "start": start,
                "end": start + len(color),
                "label": "CAR_COLOR"
            })
        
        # Поиск коробок передач
        if 'transmission' in values and values['transmission'] in text:
            transmission = values['transmission']
            start = text.find(transmission)
            entities.append({
                "start": start,
                "end": start + len(transmission),
                "label": "GEARBOX_TYPE"
            })
        
        # Поиск типов двигателя
        if 'engine_type' in values and values['engine_type'] in text:
            engine_type = values['engine_type']
            start = text.find(engine_type)
            entities.append({
                "start": start,
                "end": start + len(engine_type),
                "label": "ENGINE_TYPE"
            })
        
        # Поиск годов
        for year in [values.get('year', ''), values.get('year2', '')]:
            if year and year in text:
                start = text.find(year)
                entities.append({
                    "start": start,
                    "end": start + len(year),
                    "label": "CAR_YEAR"
                })
        
        # Поиск цен
        if 'price' in values and values['price'] in text:
            price = values['price']
            start = text.find(price)
            entities.append({
                "start": start,
                "end": start + len(price),
                "label": "PRICE"
            })
        
        # Поиск пробега
        if 'mileage' in values and values['mileage'] in text:
            mileage = values['mileage']
            start = text.find(mileage)
            entities.append({
                "start": start,
                "end": start + len(mileage),
                "label": "MILEAGE"
            })
        
        # Поиск локаций
        if 'location' in values and values['location'] in text:
            location = values['location']
            start = text.find(location)
            entities.append({
                "start": start,
                "end": start + len(location),
                "label": "LOCATION"
            })
        
        # Поиск приводов
        if 'drivetrain' in values and values['drivetrain'] in text:
            drivetrain = values['drivetrain']
            start = text.find(drivetrain)
            entities.append({
                "start": start,
                "end": start + len(drivetrain),
                "label": "DRIVETRAIN"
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
                if len(entity['label']) > len(last_entity['label']):
                    filtered[-1] = entity
                    
        return filtered
    
    def create_fine_tuning_dataset(self, num_examples: int = 2000) -> Dict[str, List[Dict[str, Any]]]:
        """Создание датасета для дообучения"""
        
        # Генерируем целевые примеры
        targeted_examples = self.generate_targeted_examples(num_examples)
        
        # Добавляем проблемные случаи
        for case in self.problematic_cases:
            targeted_examples.append({
                "text": case["text"],
                "entities": case["entities"]
            })
        
        # Разделяем на train/val/test
        random.shuffle(targeted_examples)
        
        train_size = int(len(targeted_examples) * 0.7)
        val_size = int(len(targeted_examples) * 0.2)
        
        train_examples = targeted_examples[:train_size]
        val_examples = targeted_examples[train_size:train_size + val_size]
        test_examples = targeted_examples[train_size + val_size:]
        
        return {
            "train": train_examples,
            "val": val_examples,
            "test": test_examples
        }
    
    def save_dataset(self, dataset: Dict[str, List[Dict[str, Any]]], output_dir: str = "./targeted_dataset"):
        """Сохранение датасета"""
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        for split, examples in dataset.items():
            output_path = os.path.join(output_dir, f"targeted_{split}.json")
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(examples, f, ensure_ascii=False, indent=2)
            print(f"✅ Сохранен {split} датасет: {len(examples)} примеров в {output_path}")

def main():
    """Основная функция для создания целевого датасета"""
    print("🎯 Создание целевого датасета для дообучения модели")
    print("="*60)
    
    generator = TargetedDatasetGenerator()
    
    # Создаем датасет
    dataset = generator.create_fine_tuning_dataset(num_examples=2000)
    
    # Сохраняем датасет
    generator.save_dataset(dataset)
    
    print(f"\n📊 Статистика созданного датасета:")
    print(f"   Обучающий набор: {len(dataset['train'])} примеров")
    print(f"   Валидационный набор: {len(dataset['val'])} примеров")
    print(f"   Тестовый набор: {len(dataset['test'])} примеров")
    print(f"   Всего: {sum(len(examples) for examples in dataset.values())} примеров")
    
    # Анализ распределения сущностей
    all_entities = []
    for examples in dataset.values():
        for example in examples:
            all_entities.extend(example['entities'])
    
    entity_counts = {}
    for entity in all_entities:
        label = entity['label']
        entity_counts[label] = entity_counts.get(label, 0) + 1
    
    print(f"\n🏷️  Распределение сущностей:")
    for label, count in sorted(entity_counts.items(), key=lambda x: x[1], reverse=True):
        print(f"   {label}: {count} раз")
    
    print(f"\n✅ Целевой датасет создан!")
    print("📋 Следующие шаги:")
    print("   1. Использовать датасет для дообучения модели")
    print("   2. Оценить улучшение качества")
    print("   3. Интегрировать дообученную модель")

if __name__ == "__main__":
    main()
