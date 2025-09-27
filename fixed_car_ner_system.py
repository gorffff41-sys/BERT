import re
import json
import numpy as np
import torch
from typing import Dict, List, Tuple, Any, Union
from rapidfuzz import fuzz, process
from pymorphy2 import MorphAnalyzer
from transliterate import translit
from transformers import AutoTokenizer, AutoModelForTokenClassification
from collections import defaultdict

# Известные автомобильные бренды для проверки
KNOWN_BRANDS = {
    'BMW', 'Mercedes', 'Audi', 'Toyota', 'Honda', 'Volkswagen', 'Ford', 'Chevrolet',
    'Nissan', 'Hyundai', 'Kia', 'Mazda', 'Subaru', 'Lexus', 'Infiniti', 'Acura',
    'Porsche', 'Jaguar', 'Land Rover', 'Volvo', 'Saab', 'Mitsubishi', 'Suzuki',
    'Isuzu', 'Daihatsu', 'Renault', 'Peugeot', 'Citroen', 'Fiat', 'Alfa Romeo',
    'Lancia', 'Seat', 'Skoda', 'Opel', 'Lada', 'UAZ', 'GAZ', 'KAMAZ', 'Tesla',
    'Genesis', 'BYD', 'Chery', 'Geely', 'Great Wall', 'Haval', 'Changan', 'FAW'
}

class FixedCarEntityRecognizer:
    def __init__(self, unique_values_path: str):
        self.load_unique_values(unique_values_path)
        self.setup_fuzzy_matching()
        self.setup_range_patterns()
        self.setup_enhanced_patterns()
        
    def load_unique_values(self, path: str):
        with open(path, 'r', encoding='utf-8') as f:
            self.unique_values = json.load(f)
        
        # Добавляем числовые сущности для диапазонов
        self.unique_values['PRICE_RANGE'] = []
        self.unique_values['MILEAGE_RANGE'] = []
        self.unique_values['YEAR_RANGE'] = []
        
        self.normalized_values = {}
        for entity_type, values in self.unique_values.items():
            self.normalized_values[entity_type] = self.normalize_entity_list(values)
    
    def setup_fuzzy_matching(self):
        """Настройка нечеткого сопоставления"""
        self.fuzzy_threshold = 80
        self.fuzzy_weights = {
            'BRAND': 85,
            'MODEL': 80,
            'COLOR': 90,
            'BODY_TYPE': 85,
            'TRANSMISSION': 90,
            'FUEL_TYPE': 90,
            'ENGINE_TYPE': 85
        }
    
    def setup_range_patterns(self):
        """Паттерны для распознавания диапазонов"""
        self.range_patterns = {
            'price': [
                r'(\d+[.,]?\d*)\s*[-~—]\s*(\d+[.,]?\d*)\s*(?:млн|тыс|т\.?р?|руб)',
                r'от\s*(\d+[.,]?\d*)\s*до\s*(\d+[.,]?\d*)\s*(?:млн|тыс|т\.?р?|руб)',
                r'цена\s*(\d+[.,]?\d*)\s*[-~—]\s*(\d+[.,]?\d*)',
                r'бюджет\s*(\d+[.,]?\d*)\s*[-~—]\s*(\d+[.,]?\d*)',
                r'до\s*(\d+[.,]?\d*)\s*(?:млн|тыс|т\.?р?|руб)',
                r'от\s*(\d+[.,]?\d*)\s*(?:млн|тыс|т\.?р?|руб)'
            ],
            'mileage': [
                r'пробег\s*(\d+)\s*[-~—]\s*(\d+)\s*(?:тыс|км|к)',
                r'пробег\s*от\s*(\d+)\s*до\s*(\d+)\s*(?:тыс|км|к)',
                r'пробег\s*до\s*(\d+)\s*(?:тыс|км|к)',
                r'пробег\s*от\s*(\d+)\s*(?:тыс|км|к)',
                r'(\d+)\s*[-~—]\s*(\d+)\s*тыс\s*км',
                r'(\d+)\s*к\s*[-~—]\s*(\d+)\s*к'
            ],
            'year': [
                r'(\d{4})\s*[-~—]\s*(\d{4})\s*года?',
                r'от\s*(\d{4})\s*до\s*(\d{4})\s*года?',
                r'(\d{4})\s*[-~—]\s*(\d{4})\s*г\.?в\.?',
                r'до\s*(\d{4})\s*года?',
                r'от\s*(\d{4})\s*года?'
            ],
            'doors': [
                r'(\d)\s*[-~—]\s*(\d)\s*двери?',
                r'(\d)\s*дверн?ой',
                r'(\d)\s*дв'
            ]
        }

    def setup_enhanced_patterns(self):
        """Улучшенные паттерны для извлечения сущностей"""
        self.enhanced_patterns = {
            'brand_model': [
                r'\b([A-Z][a-zA-Z-]+)\s+([A-Z0-9][a-zA-Z0-9\-]+(?:\s+[A-Za-z0-9\-]+)*)',
                r'\b([А-Я][а-я]+)\s+([А-Яа-я0-9\-]+)'
            ],
            'mileage_context': [
                r'пробег[^\d]*(\d+)[^\d]*(?:тыс|км|к)',
                r'пробегом[^\d]*(\d+)',
                r'(\d+)\s*тыс?\s*км',
                r'(\d+)\s*тысяч\s*километров'
            ],
            'price_context': [
                r'за[^\d]*(\d+[.,]?\d*)[^\d]*(?:млн|тыс|р)',
                r'бюджет[^\d]*(\d+[.,]?\d*)',
                r'цена[^\d]*(\d+[.,]?\d*)',
                r'стоимость[^\d]*(\d+[.,]?\d*)'
            ],
            'year_context': [
                r'(\d{4})\s*года?\s*выпуска',
                r'(\d{4})\s*г\.?в\.?',
                r'год\s*(\d{4})',
                r'(\d{4})\s*года?'
            ],
            'engine_type': [
                r'(дизельн\w+)\s+двигател\w+',
                r'(бензин\w+)\s+двигател\w+',
                r'(электрическ\w+)\s+двигател\w+',
                r'(гибридн\w+)\s+двигател\w+'
            ],
            'transmission': [
                r'(автомат\w*)\s+коробк\w+',
                r'(механик\w*)\s+коробк\w+',
                r'(робот\w*)\s+коробк\w+',
                r'(вариатор\w*)\s+коробк\w+'
            ]
        }

    def normalize_entity_list(self, entities: List[str]) -> List[str]:
        """Нормализация списка сущностей"""
        normalized = []
        for entity in entities:
            # Преобразуем в строку, если это не строка
            entity_str = str(entity)
            normalized.append(entity_str)
            
            # Транслитерация только для строк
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
            'авт': 'автомат',
            'мех': 'механика',
            'б/у': 'б у',
            'нов': 'новый',
            'км': 'километр',
            'тыс': 'тысяч',
            'млн': 'миллион',
            'руб': 'рублей'
        }
        
        for old, new in replacements.items():
            text = re.sub(r'\b' + re.escape(old) + r'\b', new, text, flags=re.IGNORECASE)
        
        return text

    def fix_price_normalization(self, price_str: str) -> float:
        """ИСПРАВЛЕННАЯ нормализация цен"""
        # Удаляем все нецифровые символы кроме точки
        clean_price = re.sub(r'[^\d.]', '', price_str)
        try:
            price = float(clean_price)
        except:
            return 0.0
        
        # Определяем множитель на основе контекста
        price_lower = price_str.lower()
        if 'млн' in price_lower or 'миллион' in price_lower:
            return price * 1000000  # ИСПРАВЛЕНО: было 100000
        elif 'тыс' in price_lower or 'к' in price_lower or 'тысяч' in price_lower:
            return price * 1000
        else:
            return price  # предполагаем что уже в рублях

    def normalize_mileage(self, mileage_str: str) -> int:
        """Нормализация пробега"""
        try:
            return int(mileage_str.replace(' ', ''))
        except:
            return 0

    def extract_ranges(self, text: str) -> Dict[str, Dict[str, Any]]:
        """Извлечение диапазонов значений"""
        ranges = {}
        
        # Ценовые диапазоны
        for pattern in self.range_patterns['price']:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                if len(match.groups()) == 2:
                    min_val = self.fix_price_normalization(match.group(1))
                    max_val = self.fix_price_normalization(match.group(2))
                    ranges['PRICE_RANGE'] = {'min': min_val, 'max': max_val}
                else:
                    val = self.fix_price_normalization(match.group(1))
                    if 'от' in pattern:
                        ranges['PRICE_RANGE'] = {'min': val}
                    else:
                        ranges['PRICE_RANGE'] = {'max': val}
        
        # Диапазоны пробега
        for pattern in self.range_patterns['mileage']:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                if len(match.groups()) == 2:
                    min_val = self.normalize_mileage(match.group(1))
                    max_val = self.normalize_mileage(match.group(2))
                    ranges['MILEAGE_RANGE'] = {'min': min_val, 'max': max_val}
                else:
                    val = self.normalize_mileage(match.group(1))
                    if 'от' in pattern:
                        ranges['MILEAGE_RANGE'] = {'min': val}
                    else:
                        ranges['MILEAGE_RANGE'] = {'max': val}
        
        # Диапазоны года
        for pattern in self.range_patterns['year']:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                if len(match.groups()) == 2:
                    ranges['YEAR_RANGE'] = {
                        'min': int(match.group(1)), 
                        'max': int(match.group(2))
                    }
                else:
                    val = int(match.group(1))
                    if 'от' in pattern:
                        ranges['YEAR_RANGE'] = {'min': val}
                    else:
                        ranges['YEAR_RANGE'] = {'max': val}
        
        return ranges

    def extract_numbers_with_context(self, text: str) -> Dict[str, List[str]]:
        """Извлечение чисел с учетом контекста"""
        numbers = {}
        
        # Пробег с контекстом
        for pattern in self.enhanced_patterns['mileage_context']:
            matches = re.findall(pattern, text, re.IGNORECASE)
            if matches:
                numbers['MILEAGE'] = [str(int(m) * 1000) if int(m) < 1000 else str(m) for m in matches]
                break
        
        # Цена с контекстом
        for pattern in self.enhanced_patterns['price_context']:
            matches = re.findall(pattern, text, re.IGNORECASE)
            if matches:
                numbers['PRICE'] = matches
                break
        
        # Год с контекстом
        for pattern in self.enhanced_patterns['year_context']:
            matches = re.findall(pattern, text, re.IGNORECASE)
            if matches:
                numbers['YEAR'] = matches
                break
        
        return numbers

    def enhanced_rule_based_extraction(self, text: str) -> Dict[str, List[str]]:
        """Усиленный rule-based подход"""
        entities = {}
        
        # Извлечение брендов и моделей
        for pattern in self.enhanced_patterns['brand_model']:
            matches = re.finditer(pattern, text)
            for match in matches:
                brand_candidate = match.group(1)
                model_candidate = match.group(2)
                
                # Проверяем что бренд реально существует
                if brand_candidate.upper() in KNOWN_BRANDS:
                    entities.setdefault('BRAND', []).append(brand_candidate)
                    entities.setdefault('MODEL', []).append(model_candidate)
        
        # Извлечение типа двигателя
        for pattern in self.enhanced_patterns['engine_type']:
            matches = re.findall(pattern, text, re.IGNORECASE)
            if matches:
                entities['ENGINE_TYPE'] = matches
        
        # Извлечение коробки передач
        for pattern in self.enhanced_patterns['transmission']:
            matches = re.findall(pattern, text, re.IGNORECASE)
            if matches:
                entities['TRANSMISSION'] = matches
        
        # Извлечение цветов
        color_pattern = r'\b(красн\w+|син\w+|бел\w+|черн\w+|сер\w+|зелен\w+|желт\w+|оранжев\w+|фиолетов\w+|розов\w+)\b'
        colors = re.findall(color_pattern, text, re.IGNORECASE)
        if colors:
            entities['COLOR'] = colors
        
        # Извлечение типов кузова
        body_pattern = r'\b(седан|хэтчбек|универсал|внедорожник|кроссовер|купе|кабриолет|пикап|минивэн|фургон)\b'
        bodies = re.findall(body_pattern, text, re.IGNORECASE)
        if bodies:
            entities['BODY_TYPE'] = bodies
        
        return entities

    def extract_entities_rule_based(self, text: str) -> Dict[str, List[str]]:
        """Rule-based извлечение сущностей"""
        entities = {}
        
        # Извлечение года
        year_pattern = r'\b(19|20)\d{2}\b'
        years = re.findall(year_pattern, text)
        if years:
            entities['YEAR'] = [f"20{y}" if len(y) == 2 else y for y in years]
        
        return entities

    def contextual_fuzzy_match(self, text: str, entity_type: str, context: Dict[str, List[str]]) -> List[str]:
        """Контекстное нечеткое сопоставление"""
        if entity_type not in self.unique_values:
            return []
        
        threshold = self.fuzzy_weights.get(entity_type, self.fuzzy_threshold)
        matches = []
        
        # Разбиваем текст на слова
        words = re.findall(r'\b\w+\b', text.lower())
        
        for word in words:
            # Ищем похожие сущности
            result = process.extractOne(
                word, 
                self.normalized_values[entity_type],
                scorer=fuzz.ratio
            )
            
            if result and result[1] >= threshold:
                matches.append(result[0])
        
        return matches

    def postprocess_entities(self, entities: Dict[str, List[str]], original_text: str) -> Dict[str, Any]:
        """Постобработка извлеченных сущностей"""
        normalized = {}
        
        for entity_type, values in entities.items():
            if values:
                # Удаляем дубликаты и нормализуем
                unique_values = list(set(values))
                normalized[entity_type] = unique_values[0] if len(unique_values) == 1 else unique_values
        
        return normalized

    def deduplicate_entities(self, entities: Dict[str, List[str]]) -> Dict[str, List[str]]:
        """Дедупликация сущностей"""
        deduplicated = {}
        
        # Объединяем похожие типы сущностей
        entity_groups = {
            'BRAND': ['BRAND', 'CAR_BRAND'],
            'MODEL': ['MODEL', 'CAR_MODEL'],
            'YEAR': ['YEAR', 'CAR_YEAR'],
            'MILEAGE': ['MILEAGE'],
            'PRICE': ['PRICE'],
            'COLOR': ['COLOR', 'CAR_COLOR'],
            'TRANSMISSION': ['TRANSMISSION', 'GEARBOX_TYPE'],
            'ENGINE_TYPE': ['ENGINE_TYPE'],
            'BODY_TYPE': ['BODY_TYPE'],
            'LOCATION': ['LOCATION']
        }
        
        for group_name, entity_types in entity_groups.items():
            group_values = []
            for entity_type in entity_types:
                if entity_type in entities:
                    group_values.extend(entities[entity_type])
            
            if group_values:
                # Удаляем дубликаты
                unique_values = list(set(group_values))
                deduplicated[group_name] = unique_values
        
        return deduplicated

    def cleanup_numeric_entities(self, result: Dict):
        """Очистка числовых сущностей от мусора"""
        numeric_entities = ['MILEAGE', 'PRICE', 'YEAR']
        
        for entity in numeric_entities:
            if entity in result.get('normalized', {}):
                values = result['normalized'][entity]
                if isinstance(values, list):
                    # Удаляем значения, которые явно не подходят
                    cleaned = []
                    for val in values:
                        if self.is_reasonable_value(entity, val):
                            cleaned.append(val)
                    result['normalized'][entity] = cleaned

    def is_reasonable_value(self, entity_type: str, value: str) -> bool:
        """Проверка разумности значения"""
        try:
            if entity_type == 'YEAR':
                year = int(value)
                return 1900 <= year <= 2030
            elif entity_type == 'MILEAGE':
                mileage = int(value)
                return 0 <= mileage <= 1000000  # до 1 млн км
            elif entity_type == 'PRICE':
                price = float(value)
                return 1000 <= price <= 100000000  # от 1к до 100млн руб
        except:
            return False
        return True

    def advanced_intent_detection(self, query: str) -> str:
        """Определение намерения пользователя"""
        buy_keywords = ['ищу', 'нужен', 'хочу', 'купить', 'приобрести', 'найти']
        sell_keywords = ['продаю', 'продается', 'продам', 'сдается', 'отдам']
        info_keywords = ['информация', 'расскажи', 'что', 'как', 'где']
        
        query_lower = query.lower()
        
        if any(keyword in query_lower for keyword in buy_keywords):
            return 'buy'
        elif any(keyword in query_lower for keyword in sell_keywords):
            return 'sell'
        elif any(keyword in query_lower for keyword in info_keywords):
            return 'info'
        else:
            return 'unknown'

    def advanced_condition_detection(self, query: str, entities: Dict[str, Any]) -> str:
        """Определение состояния автомобиля"""
        new_keywords = ['новый', 'новое', 'с завода', '0 км', 'нулевой пробег']
        used_keywords = ['б/у', 'б у', 'подержанный', 'в употреблении']
        
        query_lower = query.lower()
        
        if any(keyword in query_lower for keyword in new_keywords):
            return 'new'
        elif any(keyword in query_lower for keyword in used_keywords):
            return 'used'
        else:
            return 'unknown'

    def calculate_confidence(self, entities: Dict[str, List[str]], ranges: Dict[str, Dict[str, Any]]) -> float:
        """Расчет уверенности в результатах"""
        total_entities = sum(len(v) for v in entities.values())
        total_ranges = len(ranges)
        
        if total_entities == 0 and total_ranges == 0:
            return 0.0
        
        # Базовая уверенность
        confidence = min(1.0, (total_entities + total_ranges) / 10.0)
        
        return min(1.0, confidence)

    def advanced_entity_recognition(self, query: str) -> Dict[str, Any]:
        """Улучшенное распознавание сущностей"""
        processed_text = self.enhanced_preprocess_text(query)
        
        # 1. Извлечение диапазонов
        ranges = self.extract_ranges(processed_text)
        
        # 2. Усиленное rule-based извлечение
        enhanced_entities = self.enhanced_rule_based_extraction(processed_text)
        
        # 3. Извлечение чисел с контекстом
        context_numbers = self.extract_numbers_with_context(processed_text)
        
        # 4. Базовое rule-based извлечение
        rule_entities = self.extract_entities_rule_based(processed_text)
        
        # 5. Контекстное нечеткое сопоставление
        fuzzy_entities = {}
        context = {**enhanced_entities, **rule_entities, **context_numbers}
        
        for entity_type in self.unique_values.keys():
            if entity_type.endswith('_RANGE'):
                continue
            matches = self.contextual_fuzzy_match(processed_text, entity_type, context)
            if matches:
                fuzzy_entities[entity_type] = matches
        
        # 6. Объединение всех результатов
        all_entities = {}
        for entities_dict in [enhanced_entities, context_numbers, rule_entities, fuzzy_entities]:
            for entity_type, values in entities_dict.items():
                if values:
                    all_entities.setdefault(entity_type, []).extend(values)
        
        # 7. Дедупликация
        deduplicated_entities = self.deduplicate_entities(all_entities)
        
        # 8. Добавление диапазонов в normalized
        normalized = self.postprocess_entities(deduplicated_entities, query)
        normalized.update(ranges)
        
        # 9. Очистка числовых сущностей
        result = {
            "raw": [{"entity": k, "word": v} for k, v in all_entities.items()],
            "normalized": normalized,
            "ranges": ranges,
            "intent": self.advanced_intent_detection(query),
            "condition": self.advanced_condition_detection(query, normalized),
            "confidence": self.calculate_confidence(deduplicated_entities, ranges)
        }
        
        self.cleanup_numeric_entities(result)
        
        return result

# Дополнительные утилиты
class CarQueryProcessor:
    def __init__(self, recognizer: FixedCarEntityRecognizer):
        self.recognizer = recognizer
    
    def process_batch_queries(self, queries: List[str]) -> List[Dict]:
        """Обработка пакета запросов"""
        results = []
        for query in queries:
            try:
                result = self.recognizer.advanced_entity_recognition(query)
                results.append({"query": query, "result": result})
            except Exception as e:
                results.append({"query": query, "error": str(e)})
        return results

# Пример использования
def main():
    recognizer = FixedCarEntityRecognizer("unique_values_final.json")
    processor = CarQueryProcessor(recognizer)
    
    test_queries = [
        "Ищу BMW X5 2022-2024 года с пробегом 50-100 тыс км за 3-5 млн рублей",
        "Нужен красный седан с автоматом, пробег до 50к, бюджет 1.5-2 млн",
        "Продаю Toyota Camry 2019 года, пробег 80 тысяч, состояние отличное",
        "Хочу купить Audi A4 в Москве за 2 миллиона рублей",
        "Ищу Volkswagen Golf с дизельным двигателем, год от 2020"
    ]
    
    results = processor.process_batch_queries(test_queries)
    
    for result in results:
        print(f"Запрос: {result['query']}")
        if 'result' in result:
            print(f"Результат: {json.dumps(result['result'], ensure_ascii=False, indent=2)}")
        else:
            print(f"Ошибка: {result['error']}")
        print("-" * 50)

if __name__ == "__main__":
    main()
