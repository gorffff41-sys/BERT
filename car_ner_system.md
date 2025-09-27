# Система распознавания автомобильных сущностей

## Полный код системы

```python
import re
import json
import numpy as np
from typing import Dict, List, Tuple, Any, Union
from rapidfuzz import fuzz, process
from pymorphy2 import MorphAnalyzer
from transliterate import translit
import torch
from transformers import AutoTokenizer, AutoModelForTokenClassification
from collections import defaultdict

class AdvancedCarEntityRecognizer:
    def __init__(self, unique_values_path: str):
        self.load_unique_values(unique_values_path)
        self.init_models()
        self.setup_fuzzy_matching()
        self.setup_range_patterns()
        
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

    def extract_ranges(self, text: str) -> Dict[str, Dict[str, Any]]:
        """Извлечение диапазонов значений"""
        ranges = {}
        
        # Ценовые диапазоны
        for pattern in self.range_patterns['price']:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                if len(match.groups()) == 2:
                    min_val = self.normalize_price(match.group(1))
                    max_val = self.normalize_price(match.group(2))
                    ranges['PRICE_RANGE'] = {'min': min_val, 'max': max_val}
                else:
                    val = self.normalize_price(match.group(1))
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

    def advanced_entity_recognition(self, query: str) -> Dict[str, Any]:
        """Улучшенное распознавание сущностей"""
        processed_text = self.enhanced_preprocess_text(query)
        
        # 1. Извлечение диапазонов
        ranges = self.extract_ranges(processed_text)
        
        # 2. Извлечение сложных конструкций
        complex_entities = self.extract_complex_entities(processed_text)
        
        # 3. Базовое rule-based извлечение
        rule_entities = self.extract_entities_rule_based(processed_text)
        
        # 4. Контекстное нечеткое сопоставление
        fuzzy_entities = {}
        context = {**complex_entities, **rule_entities}
        
        for entity_type in self.unique_values.keys():
            if entity_type.endswith('_RANGE'):
                continue
            matches = self.contextual_fuzzy_match(processed_text, entity_type, context)
            if matches:
                fuzzy_entities[entity_type] = matches
        
        # 5. Объединение всех результатов
        all_entities = {}
        for entities_dict in [complex_entities, rule_entities, fuzzy_entities]:
            for entity_type, values in entities_dict.items():
                if values:
                    all_entities.setdefault(entity_type, []).extend(values)
        
        # 6. Добавление диапазонов в normalized
        normalized = self.postprocess_entities(all_entities, query)
        normalized.update(ranges)
        
        # 7. Улучшенное определение намерения и состояния
        intent = self.advanced_intent_detection(query)
        condition = self.advanced_condition_detection(query, normalized)
        
        return {
            "raw": [{"entity": k, "word": v} for k, v in all_entities.items()],
            "normalized": normalized,
            "ranges": ranges,
            "intent": intent,
            "condition": condition,
            "confidence": self.calculate_confidence(all_entities, ranges)
        }

# Дополнительные утилиты
class CarQueryProcessor:
    def __init__(self, recognizer: AdvancedCarEntityRecognizer):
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
    recognizer = AdvancedCarEntityRecognizer("unique_values_final.json")
    processor = CarQueryProcessor(recognizer)
    
    test_queries = [
        "Ищу BMW X5 2022-2024 года с пробегом 50-100 тыс км за 3-5 млн рублей",
        "Нужен красный седан с автоматом, пробег до 50к, бюджет 1.5-2 млн"
    ]
    
    results = processor.process_batch_queries(test_queries)
    
    for result in results:
        print(f"Запрос: {result['query']}")
        if 'result' in result:
            print(f"Результат: {json.dumps(result['result'], ensure_ascii=False, indent=2)}")

if __name__ == "__main__":
    main()