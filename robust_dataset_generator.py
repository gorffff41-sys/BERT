#!/usr/bin/env python3
"""
Создание репрезентативного датасета для дообучения модели
Исправляет проблемы переобучения и токенизации
"""

import json
import random
import re
from typing import List, Dict, Any
from itertools import product

class RobustDatasetGenerator:
    """Генератор надежного датасета для дообучения"""
    
    def __init__(self, unique_values_path: str):
        self.load_unique_values(unique_values_path)
        self.setup_templates()
        self.setup_typo_patterns()
        
    def load_unique_values(self, path: str):
        """Загрузка уникальных значений"""
        with open(path, 'r', encoding='utf-8') as f:
            self.unique_values = json.load(f)
        
        # Извлечение основных категорий
        self.brands = self.unique_values['CAR_BRAND']
        self.models = self.unique_values['CAR_MODEL']
        self.years = self.unique_values['CAR_YEAR']
        self.colors = self.unique_values['CAR_COLOR']
        self.body_types = self.unique_values['BODY_TYPE']
        self.engine_types = self.unique_values['ENGINE_TYPE']
        self.gearbox_types = self.unique_values['GEARBOX_TYPE']
        self.drivetrains = self.unique_values['DRIVETRAIN']
        self.cities = self.unique_values['CITY']
        
    def setup_templates(self):
        """Настройка шаблонов для генерации данных"""
        self.templates = {
            # Базовые шаблоны
            'basic': [
                "Ищу {brand} {model} {year} года",
                "Хочу {brand} {model} {year} г.в.",
                "Продаю {brand} {model} {year} года выпуска",
                "Нужен {brand} {model} {year}",
                "Куплю {brand} {model} {year} года",
                "Продам {brand} {model} {year} г.в."
            ],
            
            # Шаблоны с дополнительными характеристиками
            'with_features': [
                "Ищу {brand} {model} {year} года, {color} цвет",
                "Хочу {brand} {model} {year} г.в., {engine_type} двигатель",
                "Продаю {brand} {model} {year} года, {gearbox_type} КПП",
                "Нужен {brand} {model} {year}, {drivetrain} привод",
                "Куплю {brand} {model} {year} года, {body_type}",
                "Продам {brand} {model} {year} г.в., {color} цвет, {engine_type} двигатель"
            ],
            
            # Шаблоны с ценами и пробегом
            'with_price_mileage': [
                "Ищу {brand} {model} {year} года за {price} рублей",
                "Хочу {brand} {model} {year} г.в. с пробегом {mileage} км",
                "Продаю {brand} {model} {year} года, пробег {mileage} км, цена {price} руб",
                "Нужен {brand} {model} {year}, бюджет до {price} рублей",
                "Куплю {brand} {model} {year} года, пробег до {mileage} км",
                "Продам {brand} {model} {year} г.в., {mileage} км, {price} руб"
            ],
            
            # Шаблоны с локацией
            'with_location': [
                "Ищу {brand} {model} {year} года в {city}",
                "Хочу {brand} {model} {year} г.в. в городе {city}",
                "Продаю {brand} {model} {year} года в {city}",
                "Нужен {brand} {model} {year} в {city}",
                "Куплю {brand} {model} {year} года в {city}",
                "Продам {brand} {model} {year} г.в. в {city}"
            ],
            
            # Сложные шаблоны
            'complex': [
                "Ищу {brand} {model} {year} года, {color} цвет, {engine_type} двигатель, {gearbox_type} КПП",
                "Хочу {brand} {model} {year} г.в. в {city}, {drivetrain} привод",
                "Продаю {brand} {model} {year} года, {color} цвет, {engine_type} двигатель",
                "Нужен {brand} {model} {year}, {body_type}, {drivetrain} привод, в {city}",
                "Куплю {brand} {model} {year} года, {engine_type} двигатель, {gearbox_type} КПП, {color} цвет",
                "Продам {brand} {model} {year} г.в., {color} цвет, {engine_type} двигатель, {drivetrain} привод"
            ]
        }
        
    def setup_typo_patterns(self):
        """Настройка паттернов опечаток"""
        self.typo_patterns = {
            # Бренды
            'brands': {
                'BMW': ['бмв', 'БМВ', 'bmw', 'BMW'],
                'Audi': ['ауди', 'АУДИ', 'audi', 'AUDI'],
                'Toyota': ['тойота', 'ТОЙОТА', 'toyota', 'TOYOTA'],
                'Mercedes': ['мерседес', 'МЕРСЕДЕС', 'mercedes', 'MERCEDES'],
                'Volkswagen': ['фольксваген', 'ФОЛЬКСВАГЕН', 'volkswagen', 'VOLKSWAGEN'],
                'Honda': ['хонда', 'ХОНДА', 'honda', 'HONDA'],
                'Ford': ['форд', 'ФОРД', 'ford', 'FORD'],
                'Lexus': ['лексус', 'ЛЕКСУС', 'lexus', 'LEXUS'],
                'Tesla': ['тесла', 'ТЕСЛА', 'tesla', 'TESLA'],
                'Nissan': ['ниссан', 'НИССАН', 'nissan', 'NISSAN'],
                'Hyundai': ['хюндай', 'ХЮНДАЙ', 'hyundai', 'HYUNDAI'],
                'Kia': ['киа', 'КИА', 'kia', 'KIA'],
                'Skoda': ['шкода', 'ШКОДА', 'skoda', 'SKODA'],
                'Haval': ['хавал', 'ХАВАЛ', 'haval', 'HAVAL'],
                'Geely': ['джили', 'ДЖИЛИ', 'geely', 'GEELY']
            },
            
            # Модели
            'models': {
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
                'CR-V': ['кр-в', 'КР-В', 'cr-v'],
                'RX': ['рх', 'РХ', 'rx'],
                'Model 3': ['модел 3', 'МОДЕЛ 3', 'model 3']
            },
            
            # Цвета
            'colors': {
                'красный': ['красныи', 'красный', 'Красный', 'КРАСНЫЙ'],
                'синий': ['синии', 'синий', 'Синий', 'СИНИЙ'],
                'белый': ['белыи', 'белый', 'Белый', 'БЕЛЫЙ'],
                'черный': ['черныи', 'черный', 'Черный', 'ЧЕРНЫЙ'],
                'серый': ['серыи', 'серый', 'Серый', 'СЕРЫЙ'],
                'зеленый': ['зеленыи', 'зеленый', 'Зеленый', 'ЗЕЛЕНЫЙ']
            },
            
            # Типы двигателя
            'engines': {
                'бензин': ['бензиновый', 'бензиновый двигатель', 'бензин'],
                'дизель': ['дизельный', 'дизельный двигатель', 'дизель'],
                'гибрид': ['гибридный', 'гибридный двигатель', 'гибрид'],
                'электрический': ['электрический', 'электрический двигатель', 'электро']
            }
        }
    
    def add_typos(self, text: str, typo_probability: float = 0.3) -> str:
        """Добавление реалистичных опечаток в текст"""
        if random.random() > typo_probability:
            return text
        
        # Применение опечаток к брендам
        for correct, variants in self.typo_patterns['brands'].items():
            if correct.lower() in text.lower():
                if random.random() < 0.5:  # 50% chance для опечатки в бренде
                    text = re.sub(correct, random.choice(variants), text, flags=re.IGNORECASE)
        
        # Применение опечаток к моделям
        for correct, variants in self.typo_patterns['models'].items():
            if correct.lower() in text.lower():
                if random.random() < 0.4:  # 40% chance для опечатки в модели
                    text = re.sub(correct, random.choice(variants), text, flags=re.IGNORECASE)
        
        # Применение опечаток к цветам
        for correct, variants in self.typo_patterns['colors'].items():
            if correct.lower() in text.lower():
                if random.random() < 0.3:  # 30% chance для опечатки в цвете
                    text = re.sub(correct, random.choice(variants), text, flags=re.IGNORECASE)
        
        return text
    
    def generate_price_variations(self) -> List[str]:
        """Генерация вариаций цен"""
        prices = []
        
        # Простые цены
        for i in range(500, 10000, 500):
            prices.append(f"{i} тысяч")
            prices.append(f"{i} тыс")
            prices.append(f"{i}к")
        
        # Цены в миллионах
        for i in range(1, 10):
            prices.append(f"{i} млн")
            prices.append(f"{i} миллион")
            prices.append(f"{i}млн")
        
        # Диапазоны цен
        for i in range(1, 5):
            for j in range(i+1, i+3):
                prices.append(f"{i}-{j} млн")
                prices.append(f"от {i} до {j} млн")
        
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
    
    def create_entities_for_text(self, text: str, **kwargs) -> List[Dict]:
        """Создание сущностей для текста"""
        entities = []
        
        # Извлечение бренда
        if 'brand' in kwargs:
            brand = kwargs['brand']
            brand_start = text.lower().find(brand.lower())
            if brand_start != -1:
                entities.append({
                    "start": brand_start,
                    "end": brand_start + len(brand),
                    "label": "CAR_BRAND"
                })
        
        # Извлечение модели
        if 'model' in kwargs:
            model = kwargs['model']
            model_start = text.lower().find(model.lower())
            if model_start != -1:
                entities.append({
                    "start": model_start,
                    "end": model_start + len(model),
                    "label": "CAR_MODEL"
                })
        
        # Извлечение года
        if 'year' in kwargs:
            year = str(kwargs['year'])
            year_start = text.find(year)
            if year_start != -1:
                entities.append({
                    "start": year_start,
                    "end": year_start + len(year),
                    "label": "CAR_YEAR"
                })
        
        # Извлечение цвета
        if 'color' in kwargs:
            color = kwargs['color']
            color_start = text.lower().find(color.lower())
            if color_start != -1:
                entities.append({
                    "start": color_start,
                    "end": color_start + len(color),
                    "label": "CAR_COLOR"
                })
        
        # Извлечение типа двигателя
        if 'engine_type' in kwargs:
            engine = kwargs['engine_type']
            engine_start = text.lower().find(engine.lower())
            if engine_start != -1:
                entities.append({
                    "start": engine_start,
                    "end": engine_start + len(engine),
                    "label": "ENGINE_TYPE"
                })
        
        # Извлечение типа КПП
        if 'gearbox_type' in kwargs:
            gearbox = kwargs['gearbox_type']
            gearbox_start = text.lower().find(gearbox.lower())
            if gearbox_start != -1:
                entities.append({
                    "start": gearbox_start,
                    "end": gearbox_start + len(gearbox),
                    "label": "GEARBOX_TYPE"
                })
        
        # Извлечение привода
        if 'drivetrain' in kwargs:
            drivetrain = kwargs['drivetrain']
            drivetrain_start = text.lower().find(drivetrain.lower())
            if drivetrain_start != -1:
                entities.append({
                    "start": drivetrain_start,
                    "end": drivetrain_start + len(drivetrain),
                    "label": "DRIVETRAIN"
                })
        
        # Извлечение типа кузова
        if 'body_type' in kwargs:
            body_type = kwargs['body_type']
            body_start = text.lower().find(body_type.lower())
            if body_start != -1:
                entities.append({
                    "start": body_start,
                    "end": body_start + len(body_type),
                    "label": "BODY_TYPE"
                })
        
        # Извлечение локации
        if 'city' in kwargs:
            city = kwargs['city']
            city_start = text.lower().find(city.lower())
            if city_start != -1:
                entities.append({
                    "start": city_start,
                    "end": city_start + len(city),
                    "label": "LOCATION"
                })
        
        return entities
    
    def generate_robust_dataset(self, num_samples: int = 5000) -> List[Dict]:
        """Генерация надежного датасета"""
        dataset = []
        
        # Генерация базовых примеров
        basic_examples = self.generate_basic_examples(num_samples // 4)
        dataset.extend(basic_examples)
        
        # Генерация примеров с опечатками
        typo_examples = self.generate_typo_examples(num_samples // 4)
        dataset.extend(typo_examples)
        
        # Генерация сложных примеров
        complex_examples = self.generate_complex_examples(num_samples // 4)
        dataset.extend(complex_examples)
        
        # Генерация примеров с вариациями
        variation_examples = self.generate_variation_examples(num_samples // 4)
        dataset.extend(variation_examples)
        
        # Перемешивание датасета
        random.shuffle(dataset)
        
        return dataset
    
    def generate_basic_examples(self, num_samples: int) -> List[Dict]:
        """Генерация базовых примеров"""
        examples = []
        
        for _ in range(num_samples):
            # Случайный выбор параметров
            brand = random.choice(self.brands)
            model = random.choice(self.models)
            year = random.choice(self.years)
            
            # Выбор шаблона
            template = random.choice(self.templates['basic'])
            
            # Генерация текста
            text = template.format(brand=brand, model=model, year=year)
            
            # Создание сущностей
            entities = self.create_entities_for_text(text, brand=brand, model=model, year=year)
            
            examples.append({
                "text": text,
                "entities": entities
            })
        
        return examples
    
    def generate_typo_examples(self, num_samples: int) -> List[Dict]:
        """Генерация примеров с опечатками"""
        examples = []
        
        for _ in range(num_samples):
            # Случайный выбор параметров
            brand = random.choice(self.brands)
            model = random.choice(self.models)
            year = random.choice(self.years)
            
            # Выбор шаблона
            template = random.choice(self.templates['basic'])
            
            # Генерация текста
            text = template.format(brand=brand, model=model, year=year)
            
            # Добавление опечаток
            text_with_typos = self.add_typos(text, typo_probability=0.7)
            
            # Создание сущностей (оригинальные, не с опечатками)
            entities = self.create_entities_for_text(text_with_typos, brand=brand, model=model, year=year)
            
            examples.append({
                "text": text_with_typos,
                "entities": entities
            })
        
        return examples
    
    def generate_complex_examples(self, num_samples: int) -> List[Dict]:
        """Генерация сложных примеров"""
        examples = []
        
        for _ in range(num_samples):
            # Случайный выбор параметров
            brand = random.choice(self.brands)
            model = random.choice(self.models)
            year = random.choice(self.years)
            color = random.choice(self.colors)
            engine_type = random.choice(self.engine_types)
            gearbox_type = random.choice(self.gearbox_types)
            drivetrain = random.choice(self.drivetrains)
            body_type = random.choice(self.body_types)
            city = random.choice(self.cities)
            
            # Выбор сложного шаблона
            template = random.choice(self.templates['complex'])
            
            # Генерация текста с проверкой наличия всех параметров
            try:
                text = template.format(
                    brand=brand, model=model, year=year, color=color,
                    engine_type=engine_type, gearbox_type=gearbox_type,
                    drivetrain=drivetrain, body_type=body_type, city=city
                )
            except KeyError as e:
                # Если в шаблоне нет всех параметров, используем упрощенный шаблон
                template = random.choice(self.templates['with_features'])
                text = template.format(
                    brand=brand, model=model, year=year, color=color,
                    engine_type=engine_type, gearbox_type=gearbox_type,
                    drivetrain=drivetrain, body_type=body_type, city=city
                )
            
            # Создание сущностей
            entities = self.create_entities_for_text(
                text, brand=brand, model=model, year=year, color=color,
                engine_type=engine_type, gearbox_type=gearbox_type,
                drivetrain=drivetrain, body_type=body_type, city=city
            )
            
            examples.append({
                "text": text,
                "entities": entities
            })
        
        return examples
    
    def generate_variation_examples(self, num_samples: int) -> List[Dict]:
        """Генерация примеров с вариациями"""
        examples = []
        
        # Генерация вариаций цен и пробега
        prices = self.generate_price_variations()
        mileages = self.generate_mileage_variations()
        
        for _ in range(num_samples):
            # Случайный выбор параметров
            brand = random.choice(self.brands)
            model = random.choice(self.models)
            year = random.choice(self.years)
            price = random.choice(prices)
            mileage = random.choice(mileages)
            
            # Выбор шаблона с ценой и пробегом
            template = random.choice(self.templates['with_price_mileage'])
            
            # Генерация текста
            text = template.format(brand=brand, model=model, year=year, price=price, mileage=mileage)
            
            # Создание сущностей
            entities = self.create_entities_for_text(text, brand=brand, model=model, year=year)
            
            examples.append({
                "text": text,
                "entities": entities
            })
        
        return examples
    
    def save_dataset(self, dataset: List[Dict], output_path: str):
        """Сохранение датасета"""
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(dataset, f, ensure_ascii=False, indent=2)
        
        print(f"📄 Датасет сохранен в {output_path}")
        print(f"📊 Количество примеров: {len(dataset)}")

def main():
    """Основная функция для генерации датасета"""
    print("🚀 ГЕНЕРАЦИЯ РЕПРЕЗЕНТАТИВНОГО ДАТАСЕТА")
    print("=" * 60)
    
    # Инициализация генератора
    generator = RobustDatasetGenerator("unique_values_final.json")
    
    # Генерация датасета
    print("📝 Генерация датасета...")
    dataset = generator.generate_robust_dataset(num_samples=5000)
    
    # Разделение на train/val/test
    random.shuffle(dataset)
    train_size = int(len(dataset) * 0.7)
    val_size = int(len(dataset) * 0.15)
    
    train_dataset = dataset[:train_size]
    val_dataset = dataset[train_size:train_size + val_size]
    test_dataset = dataset[train_size + val_size:]
    
    # Сохранение датасетов
    generator.save_dataset(train_dataset, "robust_train.json")
    generator.save_dataset(val_dataset, "robust_val.json")
    generator.save_dataset(test_dataset, "robust_test.json")
    
    print(f"\n📊 СТАТИСТИКА ДАТАСЕТА:")
    print(f"   Train: {len(train_dataset)} примеров")
    print(f"   Val: {len(val_dataset)} примеров")
    print(f"   Test: {len(test_dataset)} примеров")
    print(f"   Всего: {len(dataset)} примеров")
    
    print(f"\n✅ РЕПРЕЗЕНТАТИВНЫЙ ДАТАСЕТ СОЗДАН!")
    print("=" * 60)

if __name__ == "__main__":
    main()
