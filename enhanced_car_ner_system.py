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

class TrainedNERModel:
    def __init__(self, model_path: str):
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForTokenClassification.from_pretrained(model_path)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        self.model.eval()
        
        self.id2label = self.model.config.id2label
        self.label2id = self.model.config.label2id
        
    def predict_entities(self, text: str) -> List[Dict[str, Any]]:
        """Предсказание сущностей в тексте"""
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding=True
        )
        
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self.model(**inputs)
            predictions = torch.argmax(outputs.logits, dim=-1)
        
        tokens = self.tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
        labels = predictions[0].cpu().numpy()
        
        entities = []
        current_entity = None
        
        for token, label_id in zip(tokens, labels):
            if token in ["[CLS]", "[SEP]", "[PAD]"]:
                continue
                
            label = self.id2label[label_id]
            
            if label.startswith("B-"):
                if current_entity:
                    entities.append(current_entity)
                current_entity = {
                    "text": token.replace("##", ""),
                    "label": label[2:],
                    "confidence": 1.0
                }
            elif label.startswith("I-") and current_entity:
                current_entity["text"] += token.replace("##", "")
            else:
                if current_entity:
                    entities.append(current_entity)
                    current_entity = None
        
        if current_entity:
            entities.append(current_entity)
            
        return entities

class AdvancedCarEntityRecognizer:
    def __init__(self, unique_values_path: str, model_path: str = "outputs/wikiann_ru_ner"):
        self.init_models(model_path)
        self.load_unique_values(unique_values_path)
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
    
    def init_models(self, model_path: str):
        """Инициализация ML модели и морфологического анализатора"""
        try:
            self.ner_model = TrainedNERModel(model_path)
            print(f"ML модель загружена из {model_path}")
        except Exception as e:
            print(f"Ошибка загрузки ML модели: {e}")
            self.ner_model = None
            
        try:
            self.morph = MorphAnalyzer()
        except Exception as e:
            print(f"Ошибка инициализации морфологического анализатора: {e}")
            self.morph = None
    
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
            
            # Морфологические формы
            if self.morph:
                try:
                    parsed = self.morph.parse(entity_str)[0]
                    for form in parsed.lexeme[:3]:  # ограничиваем количество форм
                        normalized.append(form.word)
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

    def normalize_price(self, price_str: str) -> float:
        """Нормализация цены"""
        price_str = price_str.replace(',', '.').replace(' ', '')
        try:
            price = float(price_str)
            # Если цена меньше 1000, считаем что это миллионы
            if price < 1000:
                return price * 1000000
            return price
        except:
            return 0.0

    def normalize_mileage(self, mileage_str: str) -> int:
        """Нормализация пробега"""
        try:
            return int(mileage_str.replace(' ', ''))
        except:
            return 0

    def extract_entities_rule_based(self, text: str) -> Dict[str, List[str]]:
        """Rule-based извлечение сущностей"""
        entities = {}
        
        # Извлечение года
        year_pattern = r'\b(19|20)\d{2}\b'
        years = re.findall(year_pattern, text)
        if years:
            entities['YEAR'] = [f"20{y}" if len(y) == 2 else y for y in years]
        
        # Извлечение пробега
        mileage_patterns = [
            r'(\d+)\s*(?:тыс|тысяч|к|км)',
            r'пробег\s*(\d+)',
            r'(\d+)\s*тысяч\s*километров'
        ]
        
        for pattern in mileage_patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            if matches:
                entities['MILEAGE'] = [str(int(m) * 1000) if int(m) < 1000 else str(m) for m in matches]
                break
        
        # Извлечение цены
        price_patterns = [
            r'(\d+[.,]?\d*)\s*(?:млн|миллион)',
            r'(\d+[.,]?\d*)\s*(?:тыс|тысяч)\s*(?:руб|рублей)',
            r'(\d+[.,]?\d*)\s*(?:т\.?р?|тыс\.?р?)'
        ]
        
        for pattern in price_patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            if matches:
                entities['PRICE'] = matches
                break
        
        return entities

    def extract_complex_entities(self, text: str) -> Dict[str, List[str]]:
        """Извлечение сложных конструкций"""
        entities = {}
        
        # Извлечение "бренд + модель"
        brand_model_pattern = r'\b([A-Z][a-zA-Z-]+)\s+([A-Z0-9][a-zA-Z0-9-]*)\b'
        matches = re.findall(brand_model_pattern, text)
        
        for brand, model in matches:
            if brand not in entities.get('BRAND', []):
                entities.setdefault('BRAND', []).append(brand)
            if model not in entities.get('MODEL', []):
                entities.setdefault('MODEL', []).append(model)
        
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

    def ml_entity_extraction(self, text: str) -> Dict[str, List[str]]:
        """Извлечение сущностей с помощью ML модели"""
        if not self.ner_model:
            return {}
        
        entities = {}
        ml_entities = self.ner_model.predict_entities(text)
        
        # Маппинг ML сущностей на автомобильные типы
        entity_mapping = {
            'ORG': ['BRAND', 'MODEL'],  # Организации могут быть брендами/моделями
            'LOC': ['LOCATION'],        # Локации
            'PER': ['SELLER']           # Персоны могут быть продавцами
        }
        
        for entity in ml_entities:
            entity_text = entity['text']
            entity_label = entity['label']
            
            # Определяем тип сущности
            if entity_label in entity_mapping:
                for car_type in entity_mapping[entity_label]:
                    # Проверяем, подходит ли сущность под автомобильный контекст
                    if self.is_car_related_entity(entity_text, car_type):
                        entities.setdefault(car_type, []).append(entity_text)
        
        return entities

    def is_car_related_entity(self, entity_text: str, entity_type: str) -> bool:
        """Проверка, относится ли сущность к автомобильной тематике"""
        if entity_type == 'BRAND':
            # Проверяем известные автомобильные бренды
            car_brands = ['bmw', 'mercedes', 'audi', 'toyota', 'honda', 'volkswagen', 'ford', 'chevrolet']
            return any(brand in entity_text.lower() for brand in car_brands)
        elif entity_type == 'MODEL':
            # Проверяем известные модели
            car_models = ['x5', 'c-class', 'a4', 'camry', 'civic', 'golf', 'focus', 'cruze']
            return any(model in entity_text.lower() for model in car_models)
        elif entity_type == 'LOCATION':
            # Города всегда подходят
            return True
        elif entity_type == 'SELLER':
            # Персоны могут быть продавцами
            return True
        
        return False

    def postprocess_entities(self, entities: Dict[str, List[str]], original_text: str) -> Dict[str, Any]:
        """Постобработка извлеченных сущностей"""
        normalized = {}
        
        for entity_type, values in entities.items():
            if values:
                # Удаляем дубликаты и нормализуем
                unique_values = list(set(values))
                normalized[entity_type] = unique_values[0] if len(unique_values) == 1 else unique_values
        
        return normalized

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
        
        # Бонус за ML сущности
        if self.ner_model and total_entities > 0:
            confidence += 0.1
        
        return min(1.0, confidence)

    def advanced_entity_recognition(self, query: str) -> Dict[str, Any]:
        """Улучшенное распознавание сущностей"""
        processed_text = self.enhanced_preprocess_text(query)
        
        # 1. Извлечение диапазонов
        ranges = self.extract_ranges(processed_text)
        
        # 2. ML извлечение сущностей
        ml_entities = self.ml_entity_extraction(processed_text)
        
        # 3. Извлечение сложных конструкций
        complex_entities = self.extract_complex_entities(processed_text)
        
        # 4. Базовое rule-based извлечение
        rule_entities = self.extract_entities_rule_based(processed_text)
        
        # 5. Контекстное нечеткое сопоставление
        fuzzy_entities = {}
        context = {**complex_entities, **rule_entities, **ml_entities}
        
        for entity_type in self.unique_values.keys():
            if entity_type.endswith('_RANGE'):
                continue
            matches = self.contextual_fuzzy_match(processed_text, entity_type, context)
            if matches:
                fuzzy_entities[entity_type] = matches
        
        # 6. Объединение всех результатов
        all_entities = {}
        for entities_dict in [ml_entities, complex_entities, rule_entities, fuzzy_entities]:
            for entity_type, values in entities_dict.items():
                if values:
                    all_entities.setdefault(entity_type, []).extend(values)
        
        # 7. Добавление диапазонов в normalized
        normalized = self.postprocess_entities(all_entities, query)
        normalized.update(ranges)
        
        # 8. Улучшенное определение намерения и состояния
        intent = self.advanced_intent_detection(query)
        condition = self.advanced_condition_detection(query, normalized)
        
        return {
            "raw": [{"entity": k, "word": v} for k, v in all_entities.items()],
            "normalized": normalized,
            "ranges": ranges,
            "intent": intent,
            "condition": condition,
            "confidence": self.calculate_confidence(all_entities, ranges),
            "ml_entities": ml_entities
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
