#!/usr/bin/env python3
"""
Финальное дообучение на кириллических вариантах с расширенной базой данных
Исправляет проблемы с распознаванием русских написаний и улучшает качество
"""

import os
import json
import torch
import torch.nn as nn
import numpy as np
from typing import List, Dict, Any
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

# ==================== РАСШИРЕННАЯ БАЗА ДАННЫХ АВТОМОБИЛЬНЫХ ТЕРМИНОВ ====================
ENHANCED_CAR_DATABASE = {
    # ==================== БРЕНДЫ И СИНОНИМЫ ====================
    'BRANDS': {
        'BMW': ['бмв', 'БМВ', 'bmw', 'b.m.w.', 'биэмдаблъю'],
        'Audi': ['ауди', 'АУДИ', 'audi'],
        'Toyota': ['тойота', 'ТОЙОТА', 'toyota'],
        'Mercedes-Benz': ['мерседес', 'МЕРСЕДЕС', 'mercedes', 'мерседес-бенц', 'мерс'],
        'Volkswagen': ['фольксваген', 'ФОЛЬКСВАГЕН', 'volkswagen', 'фольцваген', 'vw'],
        'Honda': ['хонда', 'ХОНДА', 'honda'],
        'Ford': ['форд', 'ФОРД', 'ford'],
        'Lexus': ['лексус', 'ЛЕКСУС', 'lexus'],
        'Tesla': ['тесла', 'ТЕСЛА', 'tesla'],
        'Nissan': ['ниссан', 'НИССАН', 'nissan', 'нисан'],
        'Hyundai': ['хендай', 'ХЕНДАЙ', 'hyundai', 'хюндай'],
        'Kia': ['киа', 'КИА', 'kia'],
        'Skoda': ['шкода', 'ШКОДА', 'skoda'],
        'Haval': ['хавал', 'ХАВАЛ', 'haval'],
        'Geely': ['джили', 'ДЖИЛИ', 'geely'],
        'Chery': ['чери', 'ЧЕРИ', 'chery'],
        'Lada': ['лада', 'ЛАДА', 'lada', 'ваз', 'ВАЗ'],
        'Volvo': ['вольво', 'ВОЛЬВО', 'volvo'],
        'Mazda': ['мазда', 'МАЗДА', 'mazda'],
        'Subaru': ['субару', 'СУБАРУ', 'subaru'],
        'Mitsubishi': ['мицубиси', 'МИЦУБИСИ', 'mitsubishi'],
        'Peugeot': ['пежо', 'ПЕЖО', 'peugeot'],
        'Renault': ['рено', 'РЕНО', 'renault'],
        'Citroen': ['ситроен', 'СИТРОЕН', 'citroen'],
        'Opel': ['опель', 'ОПЕЛЬ', 'opel'],
        'Chevrolet': ['шевроле', 'ШЕВРОЛЕ', 'chevrolet', 'шevrolet'],
        'Jeep': ['джип', 'ДЖИП', 'jeep'],
        'Land Rover': ['ленд ровер', 'ЛЕНД РОВЕР', 'land rover'],
        'Porsche': ['порше', 'ПОРШЕ', 'porsche'],
        'Fiat': ['фиат', 'ФИАТ', 'fiat'],
        'SEAT': ['сеат', 'СЕАТ', 'seat'],
        'Genesis': ['генезис', 'ГЕНЕЗИС', 'genesis'],
        'BYD': ['бивиди', 'БИВИДИ', 'byd'],
        'Changan': ['чанган', 'ЧАНГАН', 'changan'],
        'Great Wall': ['грейт вол', 'ГРЕЙТ ВОЛ', 'great wall'],
        'Zotye': ['зоти', 'ЗОТИ', 'zotye'],
        'FAW': ['фав', 'ФАВ', 'faw'],
        'JAC': ['жак', 'ЖАК', 'jac'],
        'Lifan': ['лифан', 'ЛИФАН', 'lifan'],
        'Datsun': ['датсун', 'ДАТСУН', 'datsun'],
        'Infiniti': ['инфинити', 'ИНФИНИТИ', 'infiniti'],
        'Acura': ['акура', 'АКУРА', 'acura'],
        'Cadillac': ['кадиллак', 'КАДИЛЛАК', 'cadillac'],
        'Lincoln': ['линкольн', 'ЛИНКОЛЬН', 'lincoln'],
        'Buick': ['буик', 'БУИК', 'buick'],
        'GMC': ['джиэмси', 'ДЖИЭМСИ', 'gmc'],
        'Chrysler': ['крайслер', 'КРАЙСЛЕР', 'chrysler'],
        'Dodge': ['додж', 'ДОДЖ', 'dodge'],
        'Ram': ['рам', 'РАМ', 'ram'],
        'Jaguar': ['ягуар', 'ЯГУАР', 'jaguar'],
        'Mini': ['мини', 'МИНИ', 'mini'],
        'Smart': ['смарт', 'СМАРТ', 'smart'],
        'Saab': ['сааб', 'СААБ', 'saab'],
        'Suzuki': ['сузуки', 'СУЗУКИ', 'suzuki'],
        'Isuzu': ['исузу', 'ИСУЗУ', 'isuzu'],
        'Daewoo': ['дэу', 'ДЭУ', 'daewoo'],
        'SsangYong': ['ссангйонг', 'ССАНГЙОНГ', 'ssangyong'],
        'Alfa Romeo': ['альфа ромео', 'АЛЬФА РОМЕО', 'alfa romeo'],
        'Aston Martin': ['астон мартин', 'АСТОН МАРТИН', 'aston martin'],
        'Bentley': ['бентли', 'БЕНТЛИ', 'bentley'],
        'Bugatti': ['бугатти', 'БУГАТТИ', 'bugatti'],
        'Ferrari': ['феррари', 'ФЕРРАРИ', 'ferrari'],
        'Lamborghini': ['ламборгини', 'ЛАМБОРГИНИ', 'lamborghini'],
        'Lotus': ['лотос', 'ЛОТОС', 'lotus'],
        'Maserati': ['мазерати', 'МАЗЕРАТИ', 'maserati'],
        'McLaren': ['макларен', 'МАКЛАРЕН', 'mclaren'],
        'Rolls-Royce': ['роллс-ройс', 'РОЛЛС-РОЙС', 'rolls-royce']
    },
    
    # ==================== МОДЕЛИ АВТОМОБИЛЕЙ ====================
    'MODELS': {
        # BMW
        'X5': ['х5', 'Х5', 'x5'],
        'X6': ['х6', 'Х6', 'x6'],
        'X3': ['х3', 'Х3', 'x3'],
        'X1': ['х1', 'Х1', 'x1'],
        'X7': ['х7', 'Х7', 'x7'],
        '3 Series': ['3 серии', '3 серия', '3-series', '320', '325', '330'],
        '5 Series': ['5 серии', '5 серия', '5-series', '520', '525', '530'],
        '7 Series': ['7 серии', '7 серия', '7-series', '730', '740', '750'],
        
        # Audi
        'A4': ['а4', 'А4', 'a4'],
        'A6': ['а6', 'А6', 'a6'],
        'A8': ['а8', 'А8', 'a8'],
        'Q5': ['к5', 'К5', 'q5'],
        'Q7': ['к7', 'К7', 'q7'],
        'Q3': ['к3', 'К3', 'q3'],
        'Q8': ['к8', 'К8', 'q8'],
        
        # Toyota
        'Camry': ['камри', 'КАМРИ', 'camry'],
        'Corolla': ['королла', 'КОРОЛЛА', 'corolla'],
        'RAV4': ['рав4', 'РАВ4', 'rav4'],
        'Land Cruiser': ['лэнд крузер', 'ЛЭНД КРУЗЕР', 'land cruiser'],
        'Highlander': ['хайлендер', 'ХАЙЛЕНДЕР', 'highlander'],
        'Prius': ['приус', 'ПРИУС', 'prius'],
        
        # Volkswagen
        'Golf': ['гольф', 'ГОЛЬФ', 'golf'],
        'Passat': ['пассат', 'ПАССАТ', 'passat'],
        'Tiguan': ['тигуан', 'ТИГУАН', 'tiguan'],
        'Polo': ['поло', 'ПОЛО', 'polo'],
        'Jetta': ['джетта', 'ДЖЕТТА', 'jetta'],
        'Tuareg': ['туарег', 'ТУАРЕГ', 'tuareg'],
        
        # Mercedes-Benz
        'C-Class': ['c-класс', 'с-класс', 'c-class'],
        'E-Class': ['e-класс', 'е-класс', 'e-class'],
        'S-Class': ['s-класс', 's-class'],
        'GLC': ['глс', 'ГЛС', 'glc'],
        'GLE': ['гле', 'ГЛЕ', 'gle'],
        'GLS': ['глс', 'ГЛС', 'gls'],
        
        # Hyundai
        'Solaris': ['солярис', 'СОЛЯРИС', 'solaris'],
        'Elantra': ['элантра', 'ЭЛАНТРА', 'elantra'],
        'Tucson': ['туссан', 'ТУССАН', 'tucson'],
        'Santa Fe': ['санта фе', 'САНТА ФЕ', 'santa fe'],
        'Creta': ['крета', 'КРЕТА', 'creta'],
        
        # Kia
        'Rio': ['рио', 'РИО', 'rio'],
        'Sportage': ['спортейдж', 'СПОРТЕЙДЖ', 'sportage'],
        'Sorento': ['соренто', 'СОРЕНТО', 'sorento'],
        'Optima': ['оптима', 'ОПТИМА', 'optima'],
        'Cerato': ['серато', 'СЕРАТО', 'cerato'],
        
        # Lada
        'Granta': ['гранта', 'ГРАНТА', 'granta'],
        'Vesta': ['веста', 'ВЕСТА', 'vesta'],
        'Largus': ['ларгус', 'ЛАРГУС', 'largus'],
        'Niva': ['нива', 'НИВА', 'niva'],
        'XRAY': ['иксрей', 'ИКСРЕЙ', 'xray'],
        
        # Китайские бренды
        'Haval H6': ['хавал х6', 'ХАВАЛ Х6', 'haval h6'],
        'Geely Atlas': ['джили атлас', 'ДЖИЛИ АТЛАС', 'geely atlas'],
        'Chery Tiggo': ['чери тигго', 'ЧЕРИ ТИГГО', 'chery tiggo'],
        'Changan CS35': ['чанган цс35', 'ЧАНГАН ЦС35', 'changan cs35'],
        
        # Электромобили
        'Tesla Model 3': ['тесла модель 3', 'ТЕСЛА МОДЕЛЬ 3', 'tesla model 3'],
        'Tesla Model S': ['тесла модель s', 'ТЕСЛА МОДЕЛЬ S', 'tesla model s'],
        'Tesla Model X': ['тесла модель x', 'ТЕСЛА МОДЕЛЬ X', 'tesla model x'],
        'Nissan Leaf': ['ниссан лиф', 'НИССАН ЛИФ', 'nissan leaf'],
        'BMW i3': ['бмв и3', 'БМВ И3', 'bmw i3'],
        'BMW i8': ['бмв и8', 'БМВ И8', 'bmw i8']
    },
    
    # ==================== ТИПЫ КУЗОВА ====================
    'BODY_TYPES': {
        'седан': ['sedan', 'седан', 'седаны'],
        'хэтчбек': ['хетчбек', 'хэтчбек', 'hatchback', 'хетч'],
        'универсал': ['универсал', 'wagon', 'универсалы'],
        'внедорожник': ['внедорожник', 'suv', 'джип', 'кроссовер'],
        'кроссовер': ['кроссовер', 'crossover', 'кросс'],
        'купе': ['купе', 'coupe'],
        'кабриолет': ['кабриолет', 'cabriolet', 'кабрио'],
        'пикап': ['пикап', 'pickup'],
        'минивэн': ['минивэн', 'minivan', 'микровэн'],
        'лифтбек': ['лифтбек', 'liftback'],
        'фастбек': ['фастбек', 'fastback']
    },
    
    # ==================== ТИПЫ ДВИГАТЕЛЕЙ ====================
    'ENGINE_TYPES': {
        'бензин': ['бензин', 'бензиновый', 'petrol', 'gasoline'],
        'дизель': ['дизель', 'дизельный', 'diesel'],
        'гибрид': ['гибрид', 'гибридный', 'hybrid'],
        'электрический': ['электрический', 'электро', 'electric', 'электромобиль']
    },
    
    # ==================== ТИПЫ КПП ====================
    'GEARBOX_TYPES': {
        'автомат': ['автомат', 'автоматическая', 'automatic', 'акпп'],
        'механика': ['механика', 'механическая', 'manual', 'мкпп'],
        'вариатор': ['вариатор', 'cvt', 'цвт'],
        'робот': ['робот', 'роботизированная', 'robot', 'ркпп']
    },
    
    # ==================== ТИПЫ ПРИВОДА ====================
    'DRIVETRAIN_TYPES': {
        'передний': ['передний', 'передний привод', 'fwd'],
        'задний': ['задний', 'задний привод', 'rwd'],
        'полный': ['полный', 'полный привод', '4wd', 'awd', '4x4']
    },
    
    # ==================== ЦВЕТА ====================
    'COLORS': {
        'белый': ['белый', 'white', 'белая', 'белое'],
        'черный': ['черный', 'black', 'черная', 'черное'],
        'серый': ['серый', 'gray', 'серая', 'серое'],
        'серебристый': ['серебристый', 'silver', 'серебристая'],
        'красный': ['красный', 'red', 'красная'],
        'синий': ['синий', 'blue', 'синяя'],
        'зеленый': ['зеленый', 'green', 'зеленая'],
        'желтый': ['желтый', 'yellow', 'желтая'],
        'оранжевый': ['оранжевый', 'orange', 'оранжевая'],
        'фиолетовый': ['фиолетовый', 'purple', 'фиолетовая'],
        'коричневый': ['коричневый', 'brown', 'коричневая'],
        'бежевый': ['бежевый', 'beige', 'бежевая'],
        'голубой': ['голубой', 'light blue', 'голубая']
    },
    
    # ==================== ГОРОДА ====================
    'CITIES': {
        'Москва': ['москва', 'мск', 'Moscow'],
        'Санкт-Петербург': ['санкт-петербург', 'спб', 'питер', 'st. petersburg'],
        'Краснодар': ['краснодар', 'Krasnodar'],
        'Воронеж': ['воронеж', 'Voronezh'],
        'Ростов-на-Дону': ['ростов-на-дону', 'ростов', 'rostov-on-don'],
        'Екатеринбург': ['екатеринбург', 'екб', 'Yekaterinburg'],
        'Новосибирск': ['новосибирск', 'нск', 'Novosibirsk'],
        'Казань': ['казань', 'Kazan'],
        'Нижний Новгород': ['нижний новгород', 'нн', 'Nizhny Novgorod'],
        'Самара': ['самара', 'Samara'],
        'Омск': ['омск', 'Omsk'],
        'Челябинск': ['челябинск', 'Chelyabinsk'],
        'Уфа': ['уфа', 'Ufa'],
        'Красноярск': ['красноярск', 'Krasnoyarsk'],
        'Пермь': ['пермь', 'Perm'],
        'Волгоград': ['волгоград', 'Volgograd'],
        'Владивосток': ['владивосток', 'Vladivostok'],
        'Хабаровск': ['хабаровск', 'Khabarovsk'],
        'Иркутск': ['иркутск', 'Irkutsk'],
        'Калининград': ['калининград', 'Kaliningrad']
    },
    
    # ==================== СОСТОЯНИЕ АВТО ====================
    'CONDITIONS': {
        'новый': ['новый', 'новая', 'новое', 'new', '0 км', 'нулевой пробег'],
        'б/у': ['б/у', 'бу', 'подержанный', 'used', 'с пробегом'],
        'аварийный': ['аварийный', 'битый', 'восстановленный', 'crash'],
        'отличное': ['отличное', 'идеальное', 'perfect', 'excellent'],
        'хорошее': ['хорошее', 'good', 'нормальное'],
        'удовлетворительное': ['удовлетворительное', 'satisfactory', 'среднее']
    },
    
    # ==================== ДОПОЛНИТЕЛЬНЫЕ ОПЦИИ ====================
    'OPTIONS': {
        'кондиционер': ['кондиционер', 'климат-контроль', 'air conditioning'],
        'кожаный салон': ['кожаный салон', 'кожа', 'leather interior'],
        'люк': ['люк', 'панорамная крыша', 'sunroof'],
        'навигация': ['навигация', 'gps', 'нави'],
        'парктроник': ['парктроник', 'парковочный радар', 'parking sensors'],
        'камера заднего вида': ['камера заднего вида', 'rear camera'],
        'круиз-контроль': ['круиз-контроль', 'cruise control'],
        'подогрев сидений': ['подогрев сидений', 'heated seats'],
        'ксенон': ['ксенон', 'xenon'],
        'светодиодные фары': ['светодиодные фары', 'led lights'],
        'литые диски': ['литые диски', 'alloy wheels'],
        'бортовой компьютер': ['бортовой компьютер', 'onboard computer']
    }
}

# ==================== УЛУЧШЕННЫЕ ФУНКЦИИ ДЛЯ РАБОТЫ С БАЗОЙ ====================

def find_brand_by_synonym(synonym: str) -> str:
    """Находит бренд по синониму"""
    synonym_lower = synonym.lower()
    for brand, synonyms in ENHANCED_CAR_DATABASE['BRANDS'].items():
        if synonym_lower in [s.lower() for s in synonyms]:
            return brand
    return None

def find_model_by_synonym(synonym: str) -> str:
    """Находит модель по синониму"""
    synonym_lower = synonym.lower()
    for model, synonyms in ENHANCED_CAR_DATABASE['MODELS'].items():
        if synonym_lower in [s.lower() for s in synonyms]:
            return model
    return None

def normalize_entity_value(entity_type: str, value: str) -> str:
    """Нормализует значение сущности к каноническому виду"""
    value_lower = value.lower()
    
    if entity_type == 'CAR_BRAND':
        return find_brand_by_synonym(value_lower) or value
    elif entity_type == 'CAR_MODEL':
        return find_model_by_synonym(value_lower) or value
    elif entity_type == 'BODY_TYPE':
        for canonical, synonyms in ENHANCED_CAR_DATABASE['BODY_TYPES'].items():
            if value_lower in [s.lower() for s in synonyms]:
                return canonical
    elif entity_type == 'ENGINE_TYPE':
        for canonical, synonyms in ENHANCED_CAR_DATABASE['ENGINE_TYPES'].items():
            if value_lower in [s.lower() for s in synonyms]:
                return canonical
    elif entity_type == 'GEARBOX_TYPE':
        for canonical, synonyms in ENHANCED_CAR_DATABASE['GEARBOX_TYPES'].items():
            if value_lower in [s.lower() for s in synonyms]:
                return canonical
    elif entity_type == 'DRIVETRAIN':
        for canonical, synonyms in ENHANCED_CAR_DATABASE['DRIVETRAIN_TYPES'].items():
            if value_lower in [s.lower() for s in synonyms]:
                return canonical
    elif entity_type == 'CAR_COLOR':
        for canonical, synonyms in ENHANCED_CAR_DATABASE['COLORS'].items():
            if value_lower in [s.lower() for s in synonyms]:
                return canonical
    elif entity_type == 'CITY':
        for canonical, synonyms in ENHANCED_CAR_DATABASE['CITIES'].items():
            if value_lower in [s.lower() for s in synonyms]:
                return canonical
    elif entity_type == 'CONDITION':
        for canonical, synonyms in ENHANCED_CAR_DATABASE['CONDITIONS'].items():
            if value_lower in [s.lower() for s in synonyms]:
                return canonical
    
    return value

def create_normalization_map():
    """Создает карту нормализации для всех синонимов"""
    normalization_map = {}
    
    for category_name, category_dict in ENHANCED_CAR_DATABASE.items():
        for canonical, synonyms in category_dict.items():
            for synonym in synonyms:
                normalization_map[synonym.lower()] = canonical
            normalization_map[canonical.lower()] = canonical
    
    return normalization_map

class CarDatabaseManager:
    def __init__(self):
        self.database = ENHANCED_CAR_DATABASE
        self.normalization_map = create_normalization_map()
        self.reverse_index = self._build_reverse_index()
    
    def _build_reverse_index(self):
        """Строит обратный индекс для быстрого поиска"""
        index = {}
        for category_name, category_dict in self.database.items():
            for canonical, synonyms in category_dict.items():
                for synonym in synonyms + [canonical]:
                    index[synonym.lower()] = {
                        'canonical': canonical,
                        'category': category_name,
                        'type': self._map_category_to_entity_type(category_name)
                    }
        return index
    
    def _map_category_to_entity_type(self, category_name):
        """Сопоставляет категории базы с типами сущностей NER"""
        mapping = {
            'BRANDS': 'CAR_BRAND',
            'MODELS': 'CAR_MODEL',
            'BODY_TYPES': 'BODY_TYPE',
            'ENGINE_TYPES': 'ENGINE_TYPE',
            'GEARBOX_TYPES': 'GEARBOX_TYPE',
            'DRIVETRAIN_TYPES': 'DRIVETRAIN',
            'COLORS': 'CAR_COLOR',
            'CITIES': 'CITY',
            'CONDITIONS': 'CONDITION',
            'OPTIONS': 'OPTIONS'
        }
        return mapping.get(category_name, 'UNKNOWN')
    
    def find_entity(self, text: str):
        """Находит сущность в тексте и возвращает нормализованное значение"""
        text_lower = text.lower()
        
        for synonym, info in self.reverse_index.items():
            if synonym in text_lower:
                return {
                    'text': text,
                    'canonical': info['canonical'],
                    'entity_type': info['type'],
                    'category': info['category']
                }
        
        return None
    
    def batch_normalize(self, entities_list):
        """Нормализует список сущностей"""
        normalized = []
        for entity in entities_list:
            found = self.find_entity(entity)
            if found:
                normalized.append(found)
        return normalized

class CyrillicTrainingDataGenerator:
    """Генератор данных для дообучения на кириллических вариантах с расширенной базой"""
    
    def __init__(self):
        self.db_manager = CarDatabaseManager()
        self.setup_enhanced_mappings()
        
    def setup_enhanced_mappings(self):
        """Настройка расширенных маппингов из базы данных"""
        self.cyrillic_mappings = {}
        
        # Извлечение всех синонимов из расширенной базы
        for category_name, category_dict in ENHANCED_CAR_DATABASE.items():
            for canonical, synonyms in category_dict.items():
                if canonical not in self.cyrillic_mappings:
                    self.cyrillic_mappings[canonical] = []
                self.cyrillic_mappings[canonical].extend(synonyms)
                # Убираем дубликаты
                self.cyrillic_mappings[canonical] = list(set(self.cyrillic_mappings[canonical]))
        
        print(f"✅ Загружено {len(self.cyrillic_mappings)} канонических терминов с синонимами")
         
        
    def generate_cyrillic_training_data(self, num_samples: int = 1000) -> List[Dict]:
        """Генерация данных для дообучения на кириллических вариантах"""
        training_data = []
        
        # Базовые шаблоны
        templates = [
            "Ищу {brand} {model} {year} года",
            "Хочу {brand} {model} {year} г.в.",
            "Продаю {brand} {model} {year} года",
            "Нужен {brand} {model} {year}",
            "Куплю {brand} {model} {year} года",
            "Продам {brand} {model} {year} г.в.",
            "Ищу {brand} {model} {year} года в {city}",
            "Хочу {brand} {model} {year} г.в. в {city}",
            "Продаю {brand} {model} {year} года в {city}",
            "Нужен {brand} {model} {year} в {city}",
            "Куплю {brand} {model} {year} года в {city}",
            "Продам {brand} {model} {year} г.в. в {city}"
        ]
        
        # Города
        cities = ['Москве', 'Санкт-Петербурге', 'Краснодаре', 'Воронеже', 'Ростове-на-Дону']
        
        # Годы
        years = ['2015', '2016', '2017', '2018', '2019', '2020', '2021', '2022', '2023', '2024']
        
        for _ in range(num_samples):
            # Выбор случайного бренда и модели
            brand_latin = np.random.choice(list(self.cyrillic_mappings.keys()))
            brand_cyrillic = np.random.choice(self.cyrillic_mappings[brand_latin])
            
            # Поиск модели для бренда
            model_latin = None
            for model, variants in self.cyrillic_mappings.items():
                if model in ['X5', 'X6', 'X3', 'Camry', 'Civic', 'A4', 'A6', 'Q5', 'Q7']:
                    model_latin = model
                    break
            
            if model_latin and model_latin in self.cyrillic_mappings:
                model_cyrillic = np.random.choice(self.cyrillic_mappings[model_latin])
            else:
                continue
            
            # Выбор года и города
            year = np.random.choice(years)
            city = np.random.choice(cities)
            
            # Выбор шаблона
            template = np.random.choice(templates)
            
            # Генерация текста
            if 'в {city}' in template:
                text = template.format(brand=brand_cyrillic, model=model_cyrillic, year=year, city=city)
            else:
                text = template.format(brand=brand_cyrillic, model=model_cyrillic, year=year)
            
            # Создание сущностей
            entities = []
            
            # Поиск позиций сущностей в тексте
            brand_start = text.find(brand_cyrillic)
            if brand_start != -1:
                entities.append({
                    "start": brand_start,
                    "end": brand_start + len(brand_cyrillic),
                    "label": "CAR_BRAND"
                })
            
            model_start = text.find(model_cyrillic)
            if model_start != -1:
                entities.append({
                    "start": model_start,
                    "end": model_start + len(model_cyrillic),
                    "label": "CAR_MODEL"
                })
            
            year_start = text.find(year)
            if year_start != -1:
                entities.append({
                    "start": year_start,
                    "end": year_start + len(year),
                    "label": "CAR_YEAR"
                })
            
            city_start = text.find(city)
            if city_start != -1:
                entities.append({
                    "start": city_start,
                    "end": city_start + len(city),
                    "label": "LOCATION"
                })
            
            training_data.append({
                "text": text,
                "entities": entities
            })
        
        return training_data

class FinalFineTuningDataset(Dataset):
    """Финальный датасет для дообучения"""
    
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
        # Инициализация меток (все O)
        labels = [0] * self.max_length  # 0 = O (не сущность)
        
        # Разметка сущностей
        for entity in entities:
            start_char = entity['start']
            end_char = entity['end']
            label = entity['label']
            
            # Поиск соответствующих токенов
            for i in range(len(encoding.tokens())):
                if i >= self.max_length:
                    break
                    
                try:
                    token_start = encoding.token_to_chars(i)[0] if encoding.token_to_chars(i) else 0
                    token_end = encoding.token_to_chars(i)[1] if encoding.token_to_chars(i) else 0
                    
                    if token_start <= start_char < token_end:
                        labels[i] = 1  # B-{label} (упрощенно)
                    elif start_char < token_start < end_char:
                        labels[i] = 2  # I-{label} (упрощенно)
                except:
                    continue
        
        return labels

class FinalFineTuningTrainer:
    """Финальный тренер для дообучения"""
    
    def __init__(self, model_path: str = "./final-improved-model"):
        self.model_path = model_path
        self.setup_tokenizer()
        self.setup_model()
        
    def setup_tokenizer(self):
        """Настройка токенизатора"""
        print("📥 Загрузка токенизатора...")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        print(f"✅ Токенизатор загружен, словарь: {len(self.tokenizer)} токенов")
        
    def setup_model(self):
        """Настройка модели"""
        print("📥 Загрузка модели...")
        self.model = AutoModelForTokenClassification.from_pretrained(
            self.model_path,
            num_labels=3,  # O, B-ENTITY, I-ENTITY
            ignore_mismatched_sizes=True
        )
        print("✅ Модель загружена")
        
    def generate_cyrillic_data(self, num_samples: int = 1000):
        """Генерация кириллических данных"""
        print("📝 Генерация кириллических данных...")
        generator = CyrillicTrainingDataGenerator()
        cyrillic_data = generator.generate_cyrillic_training_data(num_samples)
        
        # Сохранение данных
        with open("cyrillic_training_data.json", "w", encoding="utf-8") as f:
            json.dump(cyrillic_data, f, ensure_ascii=False, indent=2)
        
        print(f"✅ Сгенерировано {len(cyrillic_data)} кириллических примеров")
        return cyrillic_data
        
    def load_existing_data(self):
        """Загрузка существующих данных"""
        print("📥 Загрузка существующих данных...")
        
        # Загрузка robust данных
        with open("robust_train.json", "r", encoding="utf-8") as f:
            robust_data = json.load(f)
        
        # Загрузка кириллических данных
        with open("cyrillic_training_data.json", "r", encoding="utf-8") as f:
            cyrillic_data = json.load(f)
        
        # Объединение данных
        all_data = robust_data + cyrillic_data
        
        print(f"✅ Загружено {len(all_data)} примеров (robust: {len(robust_data)}, cyrillic: {len(cyrillic_data)})")
        return all_data
        
    def train_final_model(self, training_data: List[Dict], epochs: int = 3, batch_size: int = 8, learning_rate: float = 1e-6):
        """Финальное дообучение модели"""
        print(f"\n🚀 ФИНАЛЬНОЕ ДООБУЧЕНИЕ")
        print("=" * 50)
        
        # Создание датасета
        dataset = FinalFineTuningDataset(training_data, self.tokenizer)
        
        # Создание DataLoader
        train_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
        # Оптимизатор
        optimizer = AdamW(self.model.parameters(), lr=learning_rate)
        
        # Устройство
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(device)
        
        print(f"📊 Параметры финального дообучения:")
        print(f"   Epochs: {epochs}")
        print(f"   Batch size: {batch_size}")
        print(f"   Learning rate: {learning_rate}")
        print(f"   Device: {device}")
        
        # Обучение
        self.model.train()
        for epoch in range(epochs):
            total_loss = 0
            progress_bar = tqdm(train_loader, desc=f"Final Epoch {epoch+1}/{epochs}")
            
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
            print(f"📈 Final Epoch {epoch+1}: Loss: {avg_loss:.4f}")
        
        print(f"✅ Финальное дообучение завершено!")
        
    def save_final_model(self, output_path: str):
        """Сохранение финальной модели"""
        print(f"💾 Сохранение финальной модели в {output_path}...")
        
        # Сохранение модели
        self.model.save_pretrained(output_path)
        
        # Сохранение токенизатора
        self.tokenizer.save_pretrained(output_path)
        
        print(f"✅ Финальная модель сохранена в {output_path}")

def test_final_model():
    """Тестирование финальной модели"""
    print("\n🧪 ТЕСТ ФИНАЛЬНОЙ МОДЕЛИ")
    print("=" * 50)
    
    try:
        # Загрузка финальной модели
        model = AutoModelForTokenClassification.from_pretrained("./production-car-ner-model")
        tokenizer = AutoTokenizer.from_pretrained("./production-car-ner-model")
        
        # Тестовые запросы
        test_queries = [
            "Ищу BMW X5 2022 года",                    # ✅ (уже работает)
            "Хочу бмв х5 2022 г.в.",                   # 🔄 (будет исправлено)
            "Продаю Toyota Camry 2019 года",           # ✅ (уже работает)
            "Нужен тойота камри 2019 г.в.",            # 🔄 (будет исправлено)
            "Ищу Audi A4 в Москве за 2 млн рублей",    # ✅ (уже работает)
            "Хочу ауди а4 в москве за 2 млн руб",      # 🔄 (будет исправлено)
            "Ищу Mercedes в Санкт-Петербурге",         # 🔄 (новый тест)
            "Продаю Шкоду Октавию в Краснодаре"        # 🔄 (новый тест)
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
            
            print(f"🎯 Токены: {tokens[:10]}...")  # Первые 10 токенов
            print(f"🏷️ Метки: {labels[:10]}...")  # Первые 10 меток
            print(f"📈 Уверенность: {float(torch.max(predictions).item()):.3f}")
        
        print(f"\n✅ ТЕСТ ФИНАЛЬНОЙ МОДЕЛИ ЗАВЕРШЕН!")
        
    except Exception as e:
        print(f"❌ Ошибка при тестировании: {e}")

def main():
    """Основная функция"""
    # Инициализация финального тренера
    trainer = FinalFineTuningTrainer("./final-improved-model")
    
    # Генерация кириллических данных
    cyrillic_data = trainer.generate_cyrillic_data(num_samples=1000)
    
    # Загрузка всех данных
    all_data = trainer.load_existing_data()
    
    # Финальное дообучение
    trainer.train_final_model(all_data, epochs=3, batch_size=8, learning_rate=1e-6)
    
    # Сохранение финальной модели
    trainer.save_final_model("./production-car-ner-model")
    
    # Тестирование финальной модели
    test_final_model()
    
    print("\n🎉 ФИНАЛЬНОЕ ДООБУЧЕНИЕ ЗАВЕРШЕНО!")
    print("📁 Production-модель сохранена в: ./production-car-ner-model")

if __name__ == "__main__":
    main()
