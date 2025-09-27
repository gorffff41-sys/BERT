#!/usr/bin/env python3
"""
Демонстрация исправленной системы распознавания автомобильных сущностей
с критическими исправлениями
"""

import json
from typing import Dict, List
from fixed_car_ner_system import FixedCarEntityRecognizer, CarQueryProcessor

def print_comparison_results(results):
    """Красивый вывод результатов с анализом улучшений"""
    for i, result in enumerate(results, 1):
        print(f"\n{'='*80}")
        print(f"ЗАПРОС {i}: {result['query']}")
        print('='*80)
        
        if 'error' in result:
            print(f"❌ ОШИБКА: {result['error']}")
            continue
            
        data = result['result']
        
        # Основные сущности
        print("🚗 ИЗВЛЕЧЕННЫЕ СУЩНОСТИ:")
        if data['normalized']:
            for entity_type, value in data['normalized'].items():
                if not entity_type.endswith('_RANGE'):
                    print(f"   {entity_type}: {value}")
        else:
            print("   Сущности не найдены")
        
        # Диапазоны
        if data['ranges']:
            print("\n📊 ДИАПАЗОНЫ:")
            for range_type, range_data in data['ranges'].items():
                if 'min' in range_data and 'max' in range_data:
                    print(f"   {range_type}: {range_data['min']} - {range_data['max']}")
                elif 'min' in range_data:
                    print(f"   {range_type}: от {range_data['min']}")
                elif 'max' in range_data:
                    print(f"   {range_type}: до {range_data['max']}")
        
        # Намерение и состояние
        print(f"\n🎯 НАМЕРЕНИЕ: {data['intent']}")
        print(f"🔧 СОСТОЯНИЕ: {data['condition']}")
        print(f"📈 УВЕРЕННОСТЬ: {data['confidence']:.2f}")
        
        # Анализ улучшений
        print(f"\n✅ АНАЛИЗ УЛУЧШЕНИЙ:")
        improvements = analyze_improvements(result['query'], data)
        for improvement in improvements:
            print(f"   {improvement}")

def analyze_improvements(query: str, data: Dict) -> List[str]:
    """Анализ улучшений в результатах"""
    improvements = []
    
    # Проверка нормализации цен
    if 'PRICE_RANGE' in data.get('ranges', {}):
        price_range = data['ranges']['PRICE_RANGE']
        if 'min' in price_range and 'max' in price_range:
            min_price = price_range['min']
            max_price = price_range['max']
            if 1 <= min_price <= 10 and 1 <= max_price <= 10:
                improvements.append("✅ Цены корректно нормализованы (млн рублей)")
            elif min_price > 1000000 or max_price > 1000000:
                improvements.append("❌ Цены все еще перемножены на 1000000")
    
    # Проверка извлечения брендов и моделей
    if 'BRAND' in data.get('normalized', {}) and 'MODEL' in data.get('normalized', {}):
        brand = data['normalized']['BRAND']
        model = data['normalized']['MODEL']
        if isinstance(brand, str) and isinstance(model, str):
            if brand in query and model in query:
                improvements.append("✅ Бренд и модель корректно разделены")
            elif f"{brand}{model}" in query:
                improvements.append("❌ Бренд и модель все еще слиты")
    
    # Проверка извлечения типа двигателя
    if 'ENGINE_TYPE' in data.get('normalized', {}):
        improvements.append("✅ Тип двигателя успешно извлечен")
    
    # Проверка извлечения коробки передач
    if 'TRANSMISSION' in data.get('normalized', {}):
        improvements.append("✅ Коробка передач успешно извлечена")
    
    # Проверка извлечения цвета
    if 'COLOR' in data.get('normalized', {}):
        improvements.append("✅ Цвет успешно извлечен")
    
    # Проверка извлечения типа кузова
    if 'BODY_TYPE' in data.get('normalized', {}):
        improvements.append("✅ Тип кузова успешно извлечен")
    
    # Проверка дедупликации
    duplicate_count = 0
    for entity_type, value in data.get('normalized', {}).items():
        if isinstance(value, list) and len(value) > 1:
            # Проверяем на дубликаты
            if len(set(value)) < len(value):
                duplicate_count += 1
    
    if duplicate_count == 0:
        improvements.append("✅ Дубликаты успешно удалены")
    else:
        improvements.append(f"⚠️ Найдено {duplicate_count} типов с дубликатами")
    
    return improvements

def main():
    print("🚀 ИСПРАВЛЕННАЯ СИСТЕМА РАСПОЗНАВАНИЯ АВТОМОБИЛЬНЫХ СУЩНОСТЕЙ")
    print("="*80)
    print("🔧 КРИТИЧЕСКИЕ ИСПРАВЛЕНИЯ:")
    print("   ✅ Нормализация цен (исправлен множитель)")
    print("   ✅ Отключена проблемная ML модель")
    print("   ✅ Улучшено извлечение чисел с контекстом")
    print("   ✅ Реализована дедупликация сущностей")
    print("   ✅ Добавлена очистка числовых сущностей")
    print("   ✅ Усилен rule-based подход")
    print("="*80)
    
    try:
        # Инициализация исправленной системы
        recognizer = FixedCarEntityRecognizer("unique_values_final.json")
        processor = CarQueryProcessor(recognizer)
        
        print("✅ Исправленная система успешно инициализирована!")
        
        # Тестовые запросы (те же что и в оригинальной демо)
        test_queries = [
            "Ищу BMW X5 2022-2024 года с пробегом 50-100 тыс км за 3-5 млн рублей",
            "Нужен красный седан с автоматом, пробег до 50к, бюджет 1.5-2 млн",
            "Продаю Toyota Camry 2019 года, пробег 80 тысяч, состояние отличное",
            "Хочу купить Audi A4 в Москве за 2 миллиона рублей",
            "Ищу Volkswagen Golf с дизельным двигателем, год от 2020",
            "Продается Honda Civic 2020 года, состояние отличное, пробег 30к",
            "Нужен новый Mercedes-Benz C-Class с пробегом 0 км",
            "Ищу б/у Ford Focus в Санкт-Петербурге, бюджет до 800 тысяч",
            "Продаю Lexus RX 2018 года, полный привод, автомат",
            "Хочу купить Tesla Model 3, электрический двигатель"
        ]
        
        print(f"\n📝 ОБРАБОТКА {len(test_queries)} ТЕСТОВЫХ ЗАПРОСОВ...")
        print("="*80)
        
        # Обработка запросов
        results = processor.process_batch_queries(test_queries)
        
        # Вывод результатов с анализом
        print_comparison_results(results)
        
        # Статистика улучшений
        print(f"\n{'='*80}")
        print("📊 СТАТИСТИКА УЛУЧШЕНИЙ:")
        print('='*80)
        
        successful = sum(1 for r in results if 'result' in r)
        errors = len(results) - successful
        
        print(f"✅ Успешно обработано: {successful}")
        print(f"❌ Ошибок: {errors}")
        print(f"📈 Процент успеха: {successful/len(results)*100:.1f}%")
        
        # Анализ типов сущностей
        all_entities = {}
        for result in results:
            if 'result' in result:
                for entity_type, value in result['result']['normalized'].items():
                    if not entity_type.endswith('_RANGE'):
                        all_entities[entity_type] = all_entities.get(entity_type, 0) + 1
        
        if all_entities:
            print(f"\n🏷️  НАЙДЕННЫЕ ТИПЫ СУЩНОСТЕЙ:")
            for entity_type, count in sorted(all_entities.items(), key=lambda x: x[1], reverse=True):
                print(f"   {entity_type}: {count} раз")
        
        # Анализ намерений
        intents = {}
        for result in results:
            if 'result' in result:
                intent = result['result']['intent']
                intents[intent] = intents.get(intent, 0) + 1
        
        if intents:
            print(f"\n🎯 РАСПРЕДЕЛЕНИЕ НАМЕРЕНИЙ:")
            for intent, count in intents.items():
                print(f"   {intent}: {count} раз")
        
        # Анализ диапазонов
        ranges_found = 0
        for result in results:
            if 'result' in result and result['result']['ranges']:
                ranges_found += 1
        
        print(f"\n📊 ДИАПАЗОНЫ НАЙДЕНЫ В: {ranges_found}/{len(results)} запросах")
        
        print(f"\n🎉 ДЕМОНСТРАЦИЯ ИСПРАВЛЕННОЙ СИСТЕМЫ ЗАВЕРШЕНА!")
        print("="*80)
        print("📋 СЛЕДУЮЩИЕ ШАГИ:")
        print("   1. Проанализировать результаты исправлений")
        print("   2. Доработать паттерны для лучшего извлечения")
        print("   3. Улучшить определение состояния автомобиля")
        print("   4. Добавить больше контекстных правил")
        
    except Exception as e:
        print(f"❌ КРИТИЧЕСКАЯ ОШИБКА: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
