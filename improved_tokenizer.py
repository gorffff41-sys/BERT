#!/usr/bin/env python3
"""
Улучшенный токенизатор с автомобильными терминами
Исправляет проблемы токенизации в Car NER модели
"""

import os
import json
import re
import torch
import numpy as np
from typing import List, Dict, Any
from transformers import AutoTokenizer, AutoModelForTokenClassification

# Отключаем TensorFlow
os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["USE_TF"] = "0"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

class ImprovedCarTokenizer:
    """Улучшенный токенизатор с автомобильными терминами"""
    
    def __init__(self, model_path: str = "./fine-tuned-model"):
        self.model_path = model_path
        self.load_base_tokenizer()
        self.setup_automotive_vocabulary()
        self.expand_tokenizer_vocabulary()
        
    def load_base_tokenizer(self):
        """Загрузка базового токенизатора"""
        print(f"📥 Загрузка базового токенизатора из {self.model_path}...")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        print("✅ Базовый токенизатор загружен!")
        
    def setup_automotive_vocabulary(self):
        """Настройка автомобильного словаря"""
        self.automotive_terms = {
            # Критически важные бренды (полные названия)
            'brands': [
                'BMW', 'Mercedes', 'Audi', 'Toyota', 'Volkswagen', 'Honda', 
                'Ford', 'Lexus', 'Tesla', 'Nissan', 'Hyundai', 'Kia', 'Skoda',
                'Haval', 'Geely', 'Chery', 'Lada', 'Volvo', 'Mazda', 'Subaru',
                'Renault', 'Peugeot', 'Citroen', 'Opel', 'Jaguar', 'Land Rover',
                'Porsche', 'Bentley', 'Rolls Royce', 'Ferrari', 'Lamborghini',
                'Maserati', 'Alfa Romeo', 'Fiat', 'Seat', 'Dacia', 'Suzuki',
                'Mitsubishi', 'Isuzu', 'Daihatsu', 'Infiniti', 'Acura', 'Genesis'
            ],
            
            # Русские варианты брендов
            'brands_ru': [
                'бмв', 'мерседес', 'ауди', 'тойота', 'фольксваген', 'хонда',
                'форд', 'лексус', 'тесла', 'ниссан', 'хюндай', 'киа', 'шкода',
                'хавал', 'джили', 'чери', 'лада', 'вольво', 'мазда', 'субару',
                'рено', 'пежо', 'ситроен', 'опель', 'ягуар', 'ленд ровер',
                'порше', 'бентли', 'роллс ройс', 'феррари', 'ламборджини',
                'мазерати', 'альфа ромео', 'фиат', 'сеат', 'дачия', 'сузуки',
                'мицубиси', 'исузу', 'дайхацу', 'инфинити', 'акура', 'генезис'
            ],
            
            # Популярные модели
            'models': [
                'X5', 'X6', 'X3', 'X1', 'X7', 'X4', 'X2', 'X8',
                'Camry', 'Corolla', 'RAV4', 'Highlander', 'Prius', 'Land Cruiser',
                'Civic', 'Accord', 'CR-V', 'Pilot', 'Fit', 'Insight',
                'A4', 'A6', 'A8', 'A3', 'A5', 'A7', 'Q5', 'Q7', 'Q3', 'Q8',
                'Golf', 'Passat', 'Tiguan', 'Jetta', 'Beetle', 'ID.4', 'ID.3',
                'Focus', 'Fiesta', 'Mustang', 'Explorer', 'F-150', 'EcoSport',
                'RX', 'GX', 'LX', 'ES', 'IS', 'LS', 'LC', 'NX', 'UX',
                'Model 3', 'Model S', 'Model X', 'Model Y', 'Roadster',
                'Altima', 'Sentra', 'Rogue', 'Pathfinder', 'Murano', 'Leaf',
                'Elantra', 'Sonata', 'Tucson', 'Santa Fe', 'Kona', 'Ioniq',
                'Optima', 'Forte', 'Sportage', 'Sorento', 'Soul', 'Niro',
                'Octavia', 'Superb', 'Kodiaq', 'Kamiq', 'Scala', 'Fabia'
            ],
            
            # Автомобильные термины
            'automotive_terms': [
                'пробег', 'километров', 'тысяч', 'миллион', 'рублей', 'руб',
                'год', 'года', 'г.в.', 'год выпуска', 'новый', 'б/у', 'б у',
                'автомат', 'механика', 'робот', 'вариатор', 'АКПП', 'МКПП',
                'передний', 'задний', 'полный', '4WD', 'AWD', 'привод',
                'бензин', 'дизель', 'гибрид', 'электрический', 'газ',
                'седан', 'хэтчбек', 'универсал', 'кроссовер', 'внедорожник',
                'купе', 'кабриолет', 'пикап', 'минивэн', 'микроавтобус',
                'красный', 'синий', 'белый', 'черный', 'серый', 'зеленый',
                'желтый', 'оранжевый', 'фиолетовый', 'розовый', 'коричневый',
                'кондиционер', 'климат-контроль', 'навигация', 'круиз-контроль',
                'кожаный салон', 'люк', 'панорамная крыша', 'парктроник',
                'камера заднего вида', 'камера 360', 'подогрев сидений',
                'электростеклоподъемники', 'центральный замок', 'сигнализация',
                'ABS', 'ESP', 'TCS', 'EBD', 'HAC', 'HDC', 'LDW', 'FCW',
                'система стабилизации', 'антиблокировочная система',
                'система курсовой устойчивости', 'система помощи при торможении'
            ],
            
            # Единицы измерения
            'units': [
                'км', 'километров', 'тыс', 'тысяч', 'млн', 'миллион',
                'л', 'литров', 'л.с.', 'лошадиных сил', 'кВт', 'киловатт',
                'Нм', 'ньютон-метр', 'об/мин', 'оборотов в минуту'
            ],
            
            # Локации
            'locations': [
                'Москва', 'Санкт-Петербург', 'Краснодар', 'Воронеж', 'Ростов-на-Дону',
                'Казань', 'Екатеринбург', 'Новосибирск', 'Нижний Новгород', 'Самара',
                'Омск', 'Челябинск', 'Уфа', 'Волгоград', 'Пермь', 'Красноярск',
                'Саратов', 'Тольятти', 'Ижевск', 'Барнаул', 'Ульяновск', 'Тюмень',
                'Иркутск', 'Владивосток', 'Ярославль', 'Хабаровск', 'Махачкала',
                'Томск', 'Оренбург', 'Кемерово', 'Рязань', 'Астрахань', 'Пенза',
                'Липецк', 'Тула', 'Киров', 'Чебоксары', 'Калининград', 'Брянск',
                'Курск', 'Иваново', 'Магнитогорск', 'Тверь', 'Ставрополь', 'Белгород',
                'Архангельск', 'Владимир', 'Сочи', 'Курган', 'Смоленск', 'Калуга',
                'Чита', 'Орёл', 'Волжский', 'Череповец', 'Мурманск', 'Сургут',
                'Вологда', 'Владикавказ', 'Саранск', 'Тамбов', 'Стерлитамак',
                'Грозный', 'Якутск', 'Кострома', 'Комсомольск-на-Амуре', 'Петрозаводск',
                'Таганрог', 'Нижневартовск', 'Йошкар-Ола', 'Братск', 'Новороссийск',
                'Шахты', 'Дзержинск', 'Орск', 'Ангарск', 'Благовещенск', 'Прокопьевск',
                'Химки', 'Псков', 'Бийск', 'Энгельс', 'Рыбинск', 'Балашиха',
                'Северодвинск', 'Подольск', 'Королёв', 'Сыктывкар', 'Норильск',
                'Златоуст', 'Петропавловск-Камчатский', 'Каменск-Уральский',
                'Таганрог', 'Комсомольск-на-Амуре', 'Элиста', 'Назрань', 'Нальчик',
                'Черкесск', 'Магас', 'Горно-Алтайск', 'Абакан', 'Кызыл', 'Горно-Алтайск'
            ]
        }
        
    def expand_tokenizer_vocabulary(self):
        """Расширение словаря токенизатора"""
        print("🔧 Расширение словаря токенизатора автомобильными терминами...")
        
        # Сбор всех терминов
        all_terms = []
        for category, terms in self.automotive_terms.items():
            all_terms.extend(terms)
        
        # Удаление дубликатов
        unique_terms = list(set(all_terms))
        
        print(f"📝 Добавление {len(unique_terms)} автомобильных терминов...")
        
        # Добавление терминов в токенизатор
        self.tokenizer.add_tokens(unique_terms, special_tokens=False)
        
        print(f"✅ Словарь токенизатора расширен до {len(self.tokenizer)} токенов")
        
    def get_tokenizer(self):
        """Получение улучшенного токенизатора"""
        return self.tokenizer
    
    def tokenize_with_automotive_terms(self, text: str) -> Dict[str, Any]:
        """Токенизация с учетом автомобильных терминов"""
        # Предобработка текста
        processed_text = self.preprocess_text(text)
        
        # Токенизация
        tokens = self.tokenizer.tokenize(processed_text)
        token_ids = self.tokenizer.convert_tokens_to_ids(tokens)
        
        return {
            'tokens': tokens,
            'token_ids': token_ids,
            'original_text': text,
            'processed_text': processed_text
        }
    
    def preprocess_text(self, text: str) -> str:
        """Предобработка текста для лучшей токенизации"""
        # Нормализация пробелов
        text = re.sub(r'\s+', ' ', text.strip())
        
        # Разделение слипшихся слов
        text = re.sub(r'([а-я])([А-Я])', r'\1 \2', text)
        text = re.sub(r'([0-9])([а-яА-Я])', r'\1 \2', text)
        text = re.sub(r'([а-яА-Я])([0-9])', r'\1 \2', text)
        
        # Нормализация сокращений
        replacements = {
            'б/у': 'б у',
            'г.в.': 'год выпуска',
            'АКПП': 'автомат',
            'МКПП': 'механика',
            '4WD': 'полный привод',
            'AWD': 'полный привод',
            'СПб': 'Санкт-Петербург',
            'МСК': 'Москва'
        }
        
        for short, full in replacements.items():
            text = text.replace(short, full)
        
        return text
    
    def save_improved_tokenizer(self, output_path: str):
        """Сохранение улучшенного токенизатора"""
        self.tokenizer.save_pretrained(output_path)
        print(f"💾 Улучшенный токенизатор сохранен в {output_path}")

class ImprovedCarNERModel:
    """Улучшенная модель с исправленным токенизатором"""
    
    def __init__(self, model_path: str = "./fine-tuned-model"):
        self.model_path = model_path
        self.setup_improved_tokenizer()
        self.load_model()
        self.resize_model_embeddings()
        
    def setup_improved_tokenizer(self):
        """Настройка улучшенного токенизатора"""
        self.tokenizer_wrapper = ImprovedCarTokenizer(self.model_path)
        self.tokenizer = self.tokenizer_wrapper.get_tokenizer()
        
    def load_model(self):
        """Загрузка модели"""
        print(f"📥 Загрузка модели из {self.model_path}...")
        self.model = AutoModelForTokenClassification.from_pretrained(self.model_path)
        print("✅ Модель загружена!")
        
    def resize_model_embeddings(self):
        """Изменение размера эмбеддингов модели"""
        print("🔧 Изменение размера эмбеддингов модели...")
        
        old_vocab_size = self.model.config.vocab_size
        new_vocab_size = len(self.tokenizer)
        
        if new_vocab_size != old_vocab_size:
            print(f"📊 Изменение размера словаря: {old_vocab_size} → {new_vocab_size}")
            self.model.resize_token_embeddings(new_vocab_size)
            print("✅ Размер эмбеддингов изменен!")
        else:
            print("ℹ️ Размер словаря не изменился")
    
    def predict_entities(self, text: str) -> Dict[str, Any]:
        """Предсказание сущностей с улучшенным токенизатором"""
        # Токенизация с автомобильными терминами
        tokenization_result = self.tokenizer_wrapper.tokenize_with_automotive_terms(text)
        
        # Подготовка входных данных
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512
        )
        
        # Предсказание
        with torch.no_grad():
            outputs = self.model(**inputs)
            predictions = torch.nn.functional.softmax(outputs.logits, dim=-1)
            predicted_labels = torch.argmax(predictions, dim=-1)
        
        # Обработка результатов
        tokens = self.tokenizer.convert_ids_to_tokens(inputs['input_ids'][0])
        labels = predicted_labels[0].tolist()
        
        # Извлечение сущностей
        entities = self.extract_entities_from_predictions(tokens, labels)
        
        return {
            'text': text,
            'tokens': tokens,
            'predictions': labels,
            'entities': entities,
            'confidence': float(torch.max(predictions).item())
        }
    
    def extract_entities_from_predictions(self, tokens: List[str], labels: List[int]) -> Dict[str, List[str]]:
        """Извлечение сущностей из предсказаний"""
        entities = {}
        current_entity = None
        current_entity_type = None
        
        # Маппинг ID к типам сущностей
        id2label = self.model.config.id2label
        
        for i, (token, label_id) in enumerate(zip(tokens, labels)):
            if label_id == -100:  # Специальный токен
                continue
                
            label = id2label.get(label_id, 'O')
            
            if label.startswith('B-'):
                # Начало новой сущности
                if current_entity:
                    # Сохраняем предыдущую сущность
                    entity_type = current_entity_type.replace('B-', '').replace('I-', '')
                    if entity_type not in entities:
                        entities[entity_type] = []
                    entities[entity_type].append(current_entity)
                
                current_entity = token
                current_entity_type = label
                
            elif label.startswith('I-') and current_entity:
                # Продолжение сущности
                current_entity += token.replace('##', '')
                
            else:
                # Конец сущности
                if current_entity:
                    entity_type = current_entity_type.replace('B-', '').replace('I-', '')
                    if entity_type not in entities:
                        entities[entity_type] = []
                    entities[entity_type].append(current_entity)
                    current_entity = None
                    current_entity_type = None
        
        # Обработка последней сущности
        if current_entity:
            entity_type = current_entity_type.replace('B-', '').replace('I-', '')
            if entity_type not in entities:
                entities[entity_type] = []
            entities[entity_type].append(current_entity)
        
        return entities
    
    def save_improved_model(self, output_path: str):
        """Сохранение улучшенной модели"""
        print(f"💾 Сохранение улучшенной модели в {output_path}...")
        
        # Сохранение модели
        self.model.save_pretrained(output_path)
        
        # Сохранение токенизатора
        self.tokenizer_wrapper.save_improved_tokenizer(output_path)
        
        print(f"✅ Улучшенная модель сохранена в {output_path}")

def test_improved_tokenizer():
    """Тестирование улучшенного токенизатора"""
    print("🧪 ТЕСТ УЛУЧШЕННОГО ТОКЕНИЗАТОРА")
    print("=" * 60)
    
    # Инициализация улучшенной модели
    try:
        model = ImprovedCarNERModel("./fine-tuned-model")
    except Exception as e:
        print(f"❌ Ошибка инициализации: {e}")
        return
    
    # Тестовые запросы
    test_queries = [
        "Ищу BMW X5 2022 года",
        "Хочу бмв х5 2022 г.в.",  # С опечатками
        "Продаю Toyota Camry 2019 года",
        "Нужен тойота камри 2019 г.в.",  # С опечатками
        "Ищу Audi A4 в Москве за 2 млн рублей",
        "Хочу ауди а4 в москве за 2 млн руб"  # С опечатками
    ]
    
    print(f"📝 Тестирование на {len(test_queries)} запросах...")
    print("=" * 60)
    
    for i, query in enumerate(test_queries, 1):
        print(f"\n🔍 ТЕСТ {i}: {query}")
        print("-" * 40)
        
        try:
            result = model.predict_entities(query)
            
            print("🎯 ИЗВЛЕЧЕННЫЕ СУЩНОСТИ:")
            for entity_type, entities in result['entities'].items():
                print(f"   {entity_type}: {entities}")
            
            print(f"📈 УВЕРЕННОСТЬ: {result['confidence']:.3f}")
            
        except Exception as e:
            print(f"❌ Ошибка: {e}")
    
    print(f"\n✅ ТЕСТ УЛУЧШЕННОГО ТОКЕНИЗАТОРА ЗАВЕРШЕН!")
    print("=" * 60)

def main():
    """Основная функция"""
    test_improved_tokenizer()

if __name__ == "__main__":
    main()
