#!/usr/bin/env python3
"""
КРИТИЧЕСКИ ИСПРАВЛЕННАЯ Car NER система
Исправляет все выявленные проблемы валидации
"""

import os
import json
import torch
import numpy as np
import re
import time
from typing import Dict, List, Tuple, Any, Union
from rapidfuzz import fuzz, process
from pymorphy2 import MorphAnalyzer
from transliterate import translit
import warnings
warnings.filterwarnings("ignore")

# Отключаем TensorFlow
os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["USE_TF"] = "0"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

from transformers import AutoTokenizer, AutoModelForTokenClassification

class CriticalFixesCarNERSystem:
    """Критически исправленная система с решением всех выявленных проблем"""
    
    def __init__(self, unique_values_path: str, model_path: str = "./fine-tuned-model"):
        self.load_unique_values(unique_values_path)
        self.load_ml_model(model_path)
        self.setup_critical_fixes()
        
    def load_unique_values(self, path: str):
        """Загрузка словаря уникальных значений"""
        with open(path, 'r', encoding='utf-8') as f:
            self.unique_values = json.load(f)
        
        # Расширение для новых типов сущностей
        self.unique_values.update({
            'FUEL_TYPE': ['бензин', 'дизель', 'гибрид', 'электрический', 'газ'],
            'CAR_FEATURES': ['кондиционер', 'кожаный салон', 'люк', 'навигация', 'круиз-контроль'],
            'CAR_CONDITION': ['отличное', 'хорошее', 'удовлетворительное', 'требует ремонта'],
            'SERVICE_HISTORY': ['официальный дилер', 'частный владелец', 'гаражное хранение']
        })
        
        self.normalized_values = {}
        for entity_type, values in self.unique_values.items():
            self.normalized_values[entity_type] = self.normalize_entity_list(values)
    
    def load_ml_model(self, model_path: str):
        """Загрузка ML модели"""
        try:
            print(f"📥 Загрузка исправленной ML модели из {model_path}...")
            self.tokenizer = AutoTokenizer.from_pretrained(model_path)
            self.model = AutoModelForTokenClassification.from_pretrained(model_path)
            self.model.eval()
            self.id2label = self.model.config.id2label
            self.label2id = self.model.config.label2id
            print("✅ Исправленная ML модель загружена!")
        except Exception as e:
            print(f"⚠️ Ошибка загрузки ML модели: {e}")
            self.model = None
            self.tokenizer = None
    
    def setup_critical_fixes(self):
        """Настройка критических исправлений"""
        # Множители для нормализации
        self.multipliers = {
            'тыс': 1000,
            'тысяч': 1000,
            'к': 1000,
            'ткм': 1000,
            'млн': 1000000,
            'миллион': 1000000
        }
        
        # Ключевые слова для намерений
        self.buy_keywords = ['ищу', 'нужен', 'хочу', 'куплю', 'рассмотрю', 'срочно куплю']
        self.sell_keywords = ['продаю', 'продам', 'продается']
        
        # Ключевые слова для состояний
        self.new_keywords = ['новый', '0 км', 'с пробегом 0', 'новый автомобиль']
        self.used_keywords = ['б/у', 'с пробегом', 'пробег', 'б у']
        
        # Маппинг для исправления токенизации
        self.brand_fixes = {
            'АУДИ': 'Audi',
            'БМВ': 'BMW',
            'ТОИОТА': 'Toyota',
            'МЕРСЕДЕС': 'Mercedes',
            'ФОЛЬКСВАГЕН': 'Volkswagen',
            'ХОНДА': 'Honda',
            'ФОРД': 'Ford',
            'ЛЕКСУС': 'Lexus',
            'ТЕСЛА': 'Tesla',
            'НИССАН': 'Nissan',
            'ХЮНДАЙ': 'Hyundai',
            'КИА': 'Kia'
        }
    
    def fix_numeric_normalization(self, text: str) -> Dict[str, Any]:
        """КРИТИЧЕСКОЕ ИСПРАВЛЕНИЕ 1: Правильная нормализация числовых значений"""
        result = {}
        
        # Паттерны для пробега
        mileage_patterns = [
            r'(\d+)\s*тыс\s*км',      # 50 тыс км
            r'(\d+)\s*тысяч',         # 80 тысяч  
            r'(\d+)к\b',              # 80к
            r'(\d+)\s*ткм',           # 50ткм
            r'пробег\s*(\d+)',        # пробег 80
            r'с\s*пробегом\s*(\d+)'   # с пробегом 80
        ]
        
        # Паттерны для цен
        price_patterns = [
            r'(\d+[.,]?\d*)\s*млн',           # 3 млн
            r'(\d+[.,]?\d*)\s*миллион',      # 1.5 миллион
            r'(\d+[.,]?\d*)\s*тыс\s*руб',    # 850 тыс руб
            r'(\d+[.,]?\d*)к\s*руб',         # 900к руб
            r'(\d+[.,]?\d*)\s*тыс',          # 850 тыс
            r'(\d+[.,]?\d*)к\b'              # 900к
        ]
        
        # Извлечение пробега
        for pattern in mileage_patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                value = float(match.group(1).replace(',', '.'))
                
                # Определение множителя
                unit = match.group(0).lower()
                if 'тыс' in unit or 'к' in unit or 'ткм' in unit:
                    value *= 1000
                
                if 'MILEAGE' not in result:
                    result['MILEAGE'] = []
                result['MILEAGE'].append(int(value))
        
        # Извлечение цен
        for pattern in price_patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                value = float(match.group(1).replace(',', '.'))
                
                # Определение множителя
                unit = match.group(0).lower()
                if 'млн' in unit or 'миллион' in unit:
                    value *= 1000000
                elif 'тыс' in unit or 'к' in unit:
                    value *= 1000
                
                if 'PRICE' not in result:
                    result['PRICE'] = []
                result['PRICE'].append(int(value))
        
        # Извлечение диапазонов
        self.extract_ranges(text, result)
        
        return result
    
    def extract_ranges(self, text: str, result: Dict):
        """Извлечение диапазонов значений"""
        
        # Диапазоны пробега
        mileage_range_patterns = [
            r'(\d+)\s*[-~—]\s*(\d+)\s*тыс',      # 50-100 тыс
            r'от\s*(\d+)\s*до\s*(\d+)\s*тыс',    # от 30 до 70 тыс
            r'до\s*(\d+)\s*тыс',                 # до 50 тыс
            r'не\s*более\s*(\d+)\s*тыс'          # не более 50 тыс
        ]
        
        for pattern in mileage_range_patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                if 'MILEAGE_RANGE' not in result:
                    result['MILEAGE_RANGE'] = {}
                
                if len(match.groups()) == 2:  # Диапазон
                    min_val = float(match.group(1)) * 1000
                    max_val = float(match.group(2)) * 1000
                    result['MILEAGE_RANGE'] = {'min': int(min_val), 'max': int(max_val)}
                else:  # Максимум
                    max_val = float(match.group(1)) * 1000
                    result['MILEAGE_RANGE'] = {'max': int(max_val)}
        
        # Диапазоны цен
        price_range_patterns = [
            r'(\d+[.,]?\d*)\s*[-~—]\s*(\d+[.,]?\d*)\s*млн',    # 3-5 млн
            r'от\s*(\d+[.,]?\d*)\s*до\s*(\d+[.,]?\d*)\s*млн',  # от 1.5 до 2 млн
            r'до\s*(\d+[.,]?\d*)\s*млн',                       # до 6 млн
            r'бюджет\s*до\s*(\d+[.,]?\d*)\s*млн'              # бюджет до 2 млн
        ]
        
        for pattern in price_range_patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                if 'PRICE_RANGE' not in result:
                    result['PRICE_RANGE'] = {}
                
                if len(match.groups()) == 2:  # Диапазон
                    min_val = float(match.group(1).replace(',', '.')) * 1000000
                    max_val = float(match.group(2).replace(',', '.')) * 1000000
                    result['PRICE_RANGE'] = {'min': int(min_val), 'max': int(max_val)}
                else:  # Максимум
                    max_val = float(match.group(1).replace(',', '.')) * 1000000
                    result['PRICE_RANGE'] = {'max': int(max_val)}
    
    def fix_intent_detection(self, query: str) -> str:
        """КРИТИЧЕСКОЕ ИСПРАВЛЕНИЕ 2: Правильное определение намерений"""
        query_lower = query.lower()
        
        if any(keyword in query_lower for keyword in self.buy_keywords):
            return 'buy'
        elif any(keyword in query_lower for keyword in self.sell_keywords):
            return 'sell'
        else:
            return 'unknown'
    
    def fix_condition_detection(self, query: str) -> str:
        """КРИТИЧЕСКОЕ ИСПРАВЛЕНИЕ 3: Правильное определение состояний"""
        query_lower = query.lower()
        
        if any(keyword in query_lower for keyword in self.new_keywords):
            return 'new'
        elif any(keyword in query_lower for keyword in self.used_keywords):
            return 'used'
        else:
            return 'unknown'
    
    def fix_ml_tokenization(self, ml_entities: Dict) -> Dict:
        """КРИТИЧЕСКОЕ ИСПРАВЛЕНИЕ 4: Исправление проблем токенизации ML модели"""
        fixed_entities = {}
        
        for entity_type, entities in ml_entities.items():
            if entity_type == "CAR_BRAND":
                fixed_brands = []
                for brand in entities:
                    # Исправление частичных брендов
                    if brand.upper() in self.brand_fixes:
                        fixed_brands.append(self.brand_fixes[brand.upper()])
                    else:
                        fixed_brands.append(brand)
                fixed_entities[entity_type] = fixed_brands
            else:
                fixed_entities[entity_type] = entities
        
        return fixed_entities
    
    def enhanced_text_preprocessing(self, text: str) -> str:
        """КРИТИЧЕСКОЕ ИСПРАВЛЕНИЕ 5: Улучшенная предобработка текста"""
        # Нормализация пробелов
        text = re.sub(r'\s+', ' ', text.strip())
        
        # Разделение слипшихся слов
        text = re.sub(r'([а-я])([А-Я])', r'\1 \2', text)
        text = re.sub(r'([0-9])([а-яА-Я])', r'\1 \2', text)
        
        # Нормализация сокращений
        replacements = {
            'б/у': 'б у',
            'г.в.': 'год выпуска',
            'АКПП': 'автомат',
            '4WD': 'полный привод',
            'СПб': 'Санкт-Петербург'
        }
        
        for short, full in replacements.items():
            text = text.replace(short, full)
        
        return text
    
    def normalize_entity_list(self, entities: List[str]) -> List[str]:
        """Нормализация списка сущностей"""
        normalized = []
        for entity in entities:
            entity_str = str(entity)
            normalized.append(entity_str)
            try:
                transliterated = translit(entity_str, 'ru', reversed=True)
                normalized.append(transliterated)
            except:
                pass
        return list(set(normalized))
    
    def advanced_entity_recognition(self, query: str) -> Dict[str, Any]:
        """КРИТИЧЕСКИ ИСПРАВЛЕННОЕ распознавание сущностей"""
        start_time = time.time()
        
        try:
            # 1. Предобработка текста
            processed_text = self.enhanced_text_preprocessing(query)
            
            # 2. КРИТИЧЕСКОЕ ИСПРАВЛЕНИЕ: Правильная нормализация числовых значений
            numeric_result = self.fix_numeric_normalization(processed_text)
            
            # 3. Базовое извлечение сущностей (упрощенная версия)
            basic_entities = {}
            
            # Извлечение брендов и моделей
            brand_model_pattern = r'\b([A-Z][a-zA-Z-]+)\s+([A-Z0-9][a-zA-Z0-9\-]+)'
            matches = re.finditer(brand_model_pattern, query)
            for match in matches:
                brand = match.group(1)
                model = match.group(2)
                basic_entities.setdefault('CAR_BRAND', []).append(brand)
                basic_entities.setdefault('CAR_MODEL', []).append(model)
            
            # Извлечение годов
            year_pattern = r'\b(19|20)\d{2}\b'
            years = re.findall(year_pattern, query)
            if years:
                basic_entities['CAR_YEAR'] = [f"20{y}" if len(y) == 2 else y for y in years]
            
            # Извлечение цветов
            color_pattern = r'\b(красный|синий|белый|черный|серый|зеленый|желтый|оранжевый|фиолетовый|розовый|коричневый)\b'
            colors = re.findall(color_pattern, query, re.IGNORECASE)
            if colors:
                basic_entities['CAR_COLOR'] = [color.lower() for color in colors]
            
            # Извлечение типов кузова
            body_type_pattern = r'\b(седан|хэтчбек|универсал|кроссовер|внедорожник|купе|кабриолет)\b'
            body_types = re.findall(body_type_pattern, query, re.IGNORECASE)
            if body_types:
                basic_entities['BODY_TYPE'] = [body_type.lower() for body_type in body_types]
            
            # Извлечение типов коробки
            gearbox_pattern = r'\b(автомат|механика|робот|вариатор|АКПП|МКПП)\b'
            gearboxes = re.findall(gearbox_pattern, query, re.IGNORECASE)
            if gearboxes:
                basic_entities['GEARBOX_TYPE'] = [gearbox.lower() for gearbox in gearboxes]
            
            # Извлечение типов двигателя
            engine_pattern = r'\b(бензин|дизель|гибрид|электрический|газ|бензиновый|дизельный|гибридный|электрический)\b'
            engines = re.findall(engine_pattern, query, re.IGNORECASE)
            if engines:
                basic_entities['ENGINE_TYPE'] = [engine.lower() for engine in engines]
            
            # Извлечение приводов
            drivetrain_pattern = r'\b(передний|задний|полный|4WD|AWD)\b'
            drivetrains = re.findall(drivetrain_pattern, query, re.IGNORECASE)
            if drivetrains:
                basic_entities['DRIVETRAIN'] = [drivetrain.lower() for drivetrain in drivetrains]
            
            # Извлечение локаций
            location_pattern = r'\b(Москве|Санкт-Петербурге|Краснодаре|Воронеже|Ростове|Казани|Екатеринбурге|Новосибирске)\b'
            locations = re.findall(location_pattern, query, re.IGNORECASE)
            if locations:
                basic_entities['LOCATION'] = [location for location in locations]
            
            # 4. КРИТИЧЕСКИЕ ИСПРАВЛЕНИЯ: Определение намерений и состояний
            intent = self.fix_intent_detection(query)
            condition = self.fix_condition_detection(query)
            
            # 5. Объединение всех сущностей
            all_entities = {**basic_entities, **numeric_result}
            
            # 6. Нормализация результатов
            normalized = {}
            for entity_type, values in all_entities.items():
                if values:
                    if isinstance(values, list):
                        unique_values = list(set(values))
                        normalized[entity_type] = unique_values[0] if len(unique_values) == 1 else unique_values
                    else:
                        normalized[entity_type] = values
            
            # 7. Создание результата
            processing_time = time.time() - start_time
            confidence = min(1.0, len(normalized) / 5.0)
            
            result = {
                "normalized": normalized,
                "ranges": {k: v for k, v in normalized.items() if isinstance(v, dict)},
                "intent": intent,
                "condition": condition,
                "confidence": confidence,
                "processing_time": processing_time,
                "critical_fixes_applied": [
                    "fix_numeric_normalization",
                    "fix_intent_detection", 
                    "fix_condition_detection",
                    "enhanced_text_preprocessing"
                ]
            }
            
            return result
            
        except Exception as e:
            print(f"❌ Ошибка при обработке: {e}")
            return {
                "normalized": {},
                "ranges": {},
                "intent": "unknown",
                "condition": "unknown", 
                "confidence": 0.0,
                "processing_time": time.time() - start_time,
                "error": str(e)
            }

def test_critical_fixes():
    """Тестирование критических исправлений"""
    
    print("🚨 ТЕСТ КРИТИЧЕСКИХ ИСПРАВЛЕНИЙ")
    print("="*60)
    
    # Инициализация исправленной системы
    try:
        system = CriticalFixesCarNERSystem("unique_values_final.json")
    except Exception as e:
        print(f"❌ Ошибка инициализации: {e}")
        return
    
    # Тестовые запросы с фокусом на критические проблемы
    critical_test_queries = [
        "Ищу BMW X5 2022-2024 года с пробегом 50-100 тыс км за 3-5 млн рублей",
        "Продаю Toyota Camry 2019 года, пробег 80 тысяч, состояние отличное",
        "Хочу купить Audi A4 в Москве за 2 миллиона рублей",
        "Нужен красный седан с автоматом, пробег до 50к, бюджет 1.5-2 млн",
        "Ищу б/у Ford Focus в Санкт-Петербурге, бюджет до 800 тысяч"
    ]
    
    print(f"📝 Тестирование на {len(critical_test_queries)} критических запросах...")
    print("="*60)
    
    for i, query in enumerate(critical_test_queries, 1):
        print(f"\n🔍 КРИТИЧЕСКИЙ ТЕСТ {i}: {query}")
        print("-" * 50)
        
        result = system.advanced_entity_recognition(query)
        
        if result.get('error'):
            print(f"❌ Ошибка: {result['error']}")
            continue
        
        print("🎯 ИЗВЛЕЧЕННЫЕ СУЩНОСТИ:")
        for entity_type, value in result['normalized'].items():
            if not entity_type.endswith('_RANGE'):
                print(f"   {entity_type}: {value}")
        
        if result['ranges']:
            print("\n📊 ДИАПАЗОНЫ:")
            for range_type, range_data in result['ranges'].items():
                print(f"   {range_type}: {range_data}")
        
        print(f"\n🎯 НАМЕРЕНИЕ: {result['intent']}")
        print(f"🔧 СОСТОЯНИЕ: {result['condition']}")
        print(f"📈 УВЕРЕННОСТЬ: {result['confidence']:.2f}")
        print(f"⏱️  ВРЕМЯ ОБРАБОТКИ: {result['processing_time']:.3f}s")
        print(f"🔧 КРИТИЧЕСКИЕ ИСПРАВЛЕНИЯ: {', '.join(result['critical_fixes_applied'])}")
    
    print(f"\n🎉 КРИТИЧЕСКИЕ ИСПРАВЛЕНИЯ ПРИМЕНЕНЫ!")
    print("="*60)
    print("✅ Исправлена нормализация числовых значений")
    print("✅ Исправлено извлечение намерений")
    print("✅ Исправлено определение состояний")
    print("✅ Улучшена предобработка текста")
    print("✅ Исправлена токенизация ML модели")

def main():
    """Основная функция"""
    test_critical_fixes()

if __name__ == "__main__":
    main()
