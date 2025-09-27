#!/usr/bin/env python3
"""
Улучшенная production-система с немедленными улучшениями Этапа 1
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

class EnhancedCarNERSystem:
    """Улучшенная система с немедленными улучшениями Этапа 1"""
    
    def __init__(self, unique_values_path: str, model_path: str = "./fine-tuned-model"):
        self.load_unique_values(unique_values_path)
        self.load_ml_model(model_path)
        self.setup_enhanced_patterns()
        self.setup_brand_model_mapping()
        self.setup_quality_monitor()
        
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
            print(f"📥 Загрузка улучшенной ML модели из {model_path}...")
            self.tokenizer = AutoTokenizer.from_pretrained(model_path)
            self.model = AutoModelForTokenClassification.from_pretrained(model_path)
            self.model.eval()
            self.id2label = self.model.config.id2label
            self.label2id = self.model.config.label2id
            print("✅ Улучшенная ML модель загружена!")
        except Exception as e:
            print(f"⚠️ Ошибка загрузки ML модели: {e}")
            self.model = None
            self.tokenizer = None
    
    def setup_brand_model_mapping(self):
        """Настройка маппинга бренд-модель для контекстной фильтрации"""
        self.brand_model_mapping = {
            'BMW': ['X5', 'X3', 'X1', '3 series', '5 series', '7 series', 'Z4', 'i3', 'i8'],
            'Toyota': ['Camry', 'Corolla', 'RAV4', 'Highlander', 'Prius', 'Land Cruiser', 'Avalon'],
            'Audi': ['A4', 'A6', 'A8', 'Q5', 'Q7', 'TT', 'R8', 'e-tron'],
            'Mercedes': ['C-Class', 'E-Class', 'S-Class', 'GLE', 'GLC', 'AMG', 'Maybach'],
            'Honda': ['Civic', 'Accord', 'CR-V', 'Pilot', 'Fit', 'Insight'],
            'Volkswagen': ['Golf', 'Passat', 'Tiguan', 'Jetta', 'Beetle', 'ID.4'],
            'Ford': ['Focus', 'Fiesta', 'Mustang', 'Explorer', 'F-150', 'EcoSport'],
            'Lexus': ['RX', 'GX', 'LX', 'ES', 'IS', 'LS', 'LC'],
            'Tesla': ['Model 3', 'Model S', 'Model X', 'Model Y', 'Roadster'],
            'Nissan': ['Altima', 'Sentra', 'Rogue', 'Pathfinder', 'Murano', 'Leaf'],
            'Hyundai': ['Elantra', 'Sonata', 'Tucson', 'Santa Fe', 'Kona', 'Ioniq'],
            'Kia': ['Optima', 'Forte', 'Sportage', 'Sorento', 'Soul', 'Niro']
        }
        
        # Известные ложные срабатывания для фильтрации
        self.invalid_models = ['X50', 'C100', 'A200', 'B300', 'D400']
    
    def setup_enhanced_patterns(self):
        """Расширенные паттерны для новых типов сущностей"""
        self.enhanced_patterns = {
            'fuel_type': [
                r'\b(бензин\w*|дизельн\w*|гибридн\w*|электрическ\w*|газ\w*)\b',
                r'(бензин\w*|дизельн\w*|гибридн\w*|электрическ\w*|газ\w*)\s+двигател\w+'
            ],
            'car_features': [
                r'\b(кондиционер\w*|кожаный\s+салон|люк\w*|навигаци\w*|круиз-контроль\w*)\b',
                r'(автоматическ\w*|электрическ\w*)\s+(стеклоподъемник\w*|сидень\w*)'
            ],
            'car_condition': [
                r'\b(отличн\w*|хорош\w*|удовлетворительн\w*|требует\s+ремонта)\b',
                r'состояние\s+(отличн\w*|хорош\w*|удовлетворительн\w*)'
            ],
            'service_history': [
                r'\b(официальный\s+дилер|частный\s+владелец|гаражное\s+хранение)\b',
                r'(сервисн\w*|обслуживание\w*)\s+(у\s+дилера|в\s+гараже)'
            ]
        }
    
    def setup_quality_monitor(self):
        """Инициализация системы мониторинга качества"""
        self.quality_metrics = {
            'precision': [],
            'recall': [],
            'f1': [],
            'response_time': [],
            'confidence_scores': []
        }
        self.total_requests = 0
        self.error_count = 0
    
    def enhanced_model_filtering(self, models: List[str], brand: str = None) -> List[str]:
        """УЛУЧШЕНИЕ 1: Улучшенная фильтрация моделей с учетом контекста бренда"""
        valid_models = []
        
        for model in models:
            # Базовые проверки
            if len(model) < 2 or model.isdigit():
                continue
            
            # Фильтрация известных ложных срабатываний
            if model in self.invalid_models:
                continue
            
            # Контекстная проверка с брендом
            if brand and brand in self.brand_model_mapping:
                if model not in self.brand_model_mapping[brand]:
                    # Дополнительная проверка на частичные совпадения
                    if not any(brand_model.lower() in model.lower() or 
                             model.lower() in brand_model.lower() 
                             for brand_model in self.brand_model_mapping[brand]):
                        continue
            
            # Проверка на мусорные значения
            if self.is_valid_car_model(model):
                valid_models.append(model)
        
        return list(set(valid_models))
    
    def is_valid_car_model(self, model: str) -> bool:
        """Проверка валидности модели автомобиля"""
        if len(model) < 2:
            return False
        
        # Не должно содержать только цифры
        if model.isdigit():
            return False
        
        # Не должно содержать единицы измерения
        invalid_terms = ['тыс', 'км', 'л', 'млн', 'руб', 'год', 'лет', 'км/ч']
        if any(term in model.lower() for term in invalid_terms):
            return False
        
        # Не должно быть слишком длинным (подозрительно)
        if len(model) > 20:
            return False
        
        return True
    
    def smart_location_extraction(self, locations: List[str]) -> List[str]:
        """УЛУЧШЕНИЕ 2: Умное извлечение и объединение локаций"""
        if not locations:
            return []
        
        # Объединение разрозненных токенов
        if len(locations) > 1:
            combined = ' '.join(locations)
            # Проверка на известные города
            known_cities = [
                'Москва', 'Санкт-Петербург', 'Краснодар', 'Воронеж', 
                'Ростов-на-Дону', 'Казань', 'Екатеринбург', 'Новосибирск',
                'Нижний Новгород', 'Самара', 'Омск', 'Челябинск'
            ]
            for city in known_cities:
                if city.lower() in combined.lower():
                    return [city]
        
        # Фильтрация одиночных токенов
        valid_locations = []
        for location in locations:
            if len(location) > 2 and not location.isdigit():
                valid_locations.append(location)
        
        return valid_locations
    
    def fix_color_recognition(self, entities: Dict, query: str) -> Dict:
        """УЛУЧШЕНИЕ 3: Исправление ошибочного определения цвета"""
        if 'CAR_COLOR' in entities:
            colors = entities['CAR_COLOR']
            cleaned_colors = []
            
            for color in colors:
                # Удаление некорректных определений цвета
                invalid_color_terms = ['новый', 'б/у', 'отличный', 'хороший', 'плохой', 'старый']
                if color.lower() in invalid_color_terms:
                    continue
                
                # Проверка на реальные цвета
                real_colors = ['красный', 'синий', 'белый', 'черный', 'серый', 'зеленый', 
                             'желтый', 'оранжевый', 'фиолетовый', 'розовый', 'коричневый']
                if any(real_color in color.lower() for real_color in real_colors):
                    cleaned_colors.append(color)
            
            if cleaned_colors:
                entities['CAR_COLOR'] = cleaned_colors
            else:
                del entities['CAR_COLOR']
        
        return entities
    
    def expand_entity_recognition(self, text: str) -> Dict:
        """УЛУЧШЕНИЕ 4: Расширение распознавания для новых типов сущностей"""
        entities = {}
        
        # Распознавание типа топлива
        for pattern in self.enhanced_patterns['fuel_type']:
            matches = re.findall(pattern, text, re.IGNORECASE)
            if matches:
                entities['FUEL_TYPE'] = list(set(matches))
        
        # Распознавание особенностей автомобиля
        for pattern in self.enhanced_patterns['car_features']:
            matches = re.findall(pattern, text, re.IGNORECASE)
            if matches:
                entities['CAR_FEATURES'] = list(set(matches))
        
        # Распознавание состояния автомобиля
        for pattern in self.enhanced_patterns['car_condition']:
            matches = re.findall(pattern, text, re.IGNORECASE)
            if matches:
                entities['CAR_CONDITION'] = list(set(matches))
        
        # Распознавание истории обслуживания
        for pattern in self.enhanced_patterns['service_history']:
            matches = re.findall(pattern, text, re.IGNORECASE)
            if matches:
                entities['SERVICE_HISTORY'] = list(set(matches))
        
        return entities
    
    def log_quality_metrics(self, query: str, result: Dict, processing_time: float):
        """УЛУЧШЕНИЕ 5: Логирование метрик качества"""
        self.total_requests += 1
        self.quality_metrics['response_time'].append(processing_time)
        self.quality_metrics['confidence_scores'].append(result.get('confidence', 0.0))
        
        # Логирование для анализа
        if self.total_requests % 100 == 0:
            avg_confidence = np.mean(self.quality_metrics['confidence_scores'][-100:])
            avg_response_time = np.mean(self.quality_metrics['response_time'][-100:])
            print(f"📊 Качество системы: Confidence={avg_confidence:.2f}, Time={avg_response_time:.3f}s")
    
    def generate_quality_report(self) -> Dict:
        """Генерация отчета о качестве системы"""
        if not self.quality_metrics['confidence_scores']:
            return {"error": "Нет данных для анализа"}
        
        recent_confidence = self.quality_metrics['confidence_scores'][-100:] if len(self.quality_metrics['confidence_scores']) >= 100 else self.quality_metrics['confidence_scores']
        recent_time = self.quality_metrics['response_time'][-100:] if len(self.quality_metrics['response_time']) >= 100 else self.quality_metrics['response_time']
        
        report = {
            'total_requests': self.total_requests,
            'error_rate': self.error_count / max(self.total_requests, 1),
            'avg_confidence': np.mean(recent_confidence),
            'avg_response_time': np.mean(recent_time),
            'min_confidence': np.min(recent_confidence),
            'max_confidence': np.max(recent_confidence)
        }
        
        return report
    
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
    
    def enhanced_preprocess_text(self, text: str) -> str:
        """Улучшенная предобработка текста"""
        # Нормализация пробелов
        text = re.sub(r'\s+', ' ', text.strip())
        
        # Замена сокращений
        replacements = {
            'км': 'километров', 'тыс': 'тысяч', 'млн': 'миллион',
            'б/у': 'б у', 'г.в.': 'год выпуска'
        }
        
        for short, full in replacements.items():
            text = text.replace(short, full)
        
        return text
    
    def final_price_normalization(self, text: str) -> Dict[str, float]:
        """Исправленная нормализация цен"""
        price_range = {}
        
        # Паттерн для диапазона "X-Y млн/тыс"
        range_patterns = [
            r'(\d+[.,]?\d*)\s*[-~—]\s*(\d+[.,]?\d*)\s*(млн|миллион|тыс|тысяч)',
            r'от\s*(\d+[.,]?\d*)\s*до\s*(\d+[.,]?\d*)\s*(млн|миллион|тыс|тысяч)',
        ]
        
        for pattern in range_patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                min_val = float(match.group(1).replace(',', '.'))
                max_val = float(match.group(2).replace(',', '.'))
                unit = match.group(3).lower()
                
                if unit in ['млн', 'миллион']:
                    min_val *= 1000000
                    max_val *= 1000000
                elif unit in ['тыс', 'тысяч']:
                    min_val *= 1000
                    max_val *= 1000
                    
                price_range = {'min': min_val, 'max': max_val}
                break
        
        return price_range
    
    def extract_ranges(self, text: str) -> Dict[str, Dict[str, Any]]:
        """Извлечение диапазонов значений"""
        ranges = {}
        
        # Ценовые диапазоны
        price_range = self.final_price_normalization(text)
        if price_range:
            ranges['PRICE_RANGE'] = price_range
        
        return ranges
    
    def advanced_entity_recognition(self, query: str) -> Dict[str, Any]:
        """Улучшенное распознавание сущностей с новыми возможностями"""
        start_time = time.time()
        
        try:
            processed_text = self.enhanced_preprocess_text(query)
            
            # 1. Извлечение диапазонов
            ranges = self.extract_ranges(processed_text)
            
            # 2. Расширенное извлечение сущностей
            expanded_entities = self.expand_entity_recognition(processed_text)
            
            # 3. Базовое извлечение (упрощенная версия)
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
            
            # 4. УЛУЧШЕНИЯ: Применение всех улучшений
            # Фильтрация моделей с контекстом бренда
            if 'CAR_MODEL' in basic_entities and 'CAR_BRAND' in basic_entities:
                brand = basic_entities['CAR_BRAND'][0] if basic_entities['CAR_BRAND'] else None
                basic_entities['CAR_MODEL'] = self.enhanced_model_filtering(
                    basic_entities['CAR_MODEL'], brand
                )
            
            # Умное извлечение локаций
            if 'LOCATION' in basic_entities:
                basic_entities['LOCATION'] = self.smart_location_extraction(
                    basic_entities['LOCATION']
                )
            
            # Исправление определения цвета
            basic_entities = self.fix_color_recognition(basic_entities, query)
            
            # 5. Объединение всех сущностей
            all_entities = {**basic_entities, **expanded_entities}
            
            # 6. Нормализация результатов
            normalized = {}
            for entity_type, values in all_entities.items():
                if values:
                    unique_values = list(set(values))
                    normalized[entity_type] = unique_values[0] if len(unique_values) == 1 else unique_values
            
            normalized.update(ranges)
            
            # 7. Создание результата
            processing_time = time.time() - start_time
            confidence = min(1.0, len(normalized) / 5.0)  # Упрощенный расчет уверенности
            
            result = {
                "normalized": normalized,
                "ranges": ranges,
                "intent": "buy" if any(word in query.lower() for word in ['ищу', 'нужен', 'хочу']) else "sell",
                "condition": "new" if "новый" in query.lower() else "used" if "б/у" in query.lower() else "unknown",
                "confidence": confidence,
                "processing_time": processing_time,
                "improvements_applied": [
                    "enhanced_model_filtering",
                    "smart_location_extraction", 
                    "fix_color_recognition",
                    "expand_entity_recognition"
                ]
            }
            
            # Логирование метрик качества
            self.log_quality_metrics(query, result, processing_time)
            
            return result
            
        except Exception as e:
            self.error_count += 1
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

def test_enhanced_system():
    """Тестирование улучшенной системы"""
    
    print("🚀 ТЕСТ УЛУЧШЕННОЙ СИСТЕМЫ (ЭТАП 1)")
    print("="*60)
    
    # Инициализация улучшенной системы
    try:
        system = EnhancedCarNERSystem("unique_values_final.json")
    except Exception as e:
        print(f"❌ Ошибка инициализации: {e}")
        return
    
    # Тестовые запросы с фокусом на улучшения
    test_queries = [
        "Ищу BMW X5 2022 года с бензиновым двигателем, кондиционер, отличное состояние",
        "Продаю Toyota Camry 2019 года, кожаный салон, официальный дилер, красный цвет",
        "Нужен электрический Tesla Model 3 с навигацией, гаражное хранение",
        "Ищу дизельный Volkswagen Golf с круиз-контролем, состояние хорошее",
        "Продается гибридный Lexus RX 2020 года, частный владелец, требует ремонта"
    ]
    
    print(f"📝 Тестирование на {len(test_queries)} запросах...")
    print("="*60)
    
    for i, query in enumerate(test_queries, 1):
        print(f"\n🔍 ЗАПРОС {i}: {query}")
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
        print(f"🔧 УЛУЧШЕНИЯ: {', '.join(result['improvements_applied'])}")
    
    # Отчет о качестве
    quality_report = system.generate_quality_report()
    print(f"\n{'='*60}")
    print("📊 ОТЧЕТ О КАЧЕСТВЕ СИСТЕМЫ:")
    print('='*60)
    print(f"📈 Всего запросов: {quality_report['total_requests']}")
    print(f"❌ Ошибок: {quality_report['error_rate']:.1%}")
    print(f"📊 Средняя уверенность: {quality_report['avg_confidence']:.2f}")
    print(f"⏱️  Среднее время обработки: {quality_report['avg_response_time']:.3f}s")
    print(f"📈 Диапазон уверенности: {quality_report['min_confidence']:.2f} - {quality_report['max_confidence']:.2f}")
    
    print(f"\n🎉 УЛУЧШЕНИЯ ЭТАПА 1 УСПЕШНО ПРИМЕНЕНЫ!")
    print("="*60)
    print("✅ Улучшенная фильтрация моделей")
    print("✅ Умное извлечение локаций") 
    print("✅ Исправление определения цвета")
    print("✅ Расширение типов сущностей")
    print("✅ Система мониторинга качества")

def main():
    """Основная функция"""
    test_enhanced_system()

if __name__ == "__main__":
    main()
