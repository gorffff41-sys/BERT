#!/usr/bin/env python3
"""
Демонстрация системы распознавания автомобильных сущностей
с интеграцией ML модели и rule-based методов
"""

import json
from enhanced_car_ner_system import AdvancedCarEntityRecognizer, CarQueryProcessor

def print_results(results):
    """Красивый вывод результатов"""
    for i, result in enumerate(results, 1):
        print(f"\n{'='*60}")
        print(f"ЗАПРОС {i}: {result['query']}")
        print('='*60)
        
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
        
        # ML сущности
        if data['ml_entities']:
            print("\n🤖 ML СУЩНОСТИ:")
            for entity_type, values in data['ml_entities'].items():
                print(f"   {entity_type}: {values}")

def main():
    print("🚀 ИНИЦИАЛИЗАЦИЯ СИСТЕМЫ РАСПОЗНАВАНИЯ АВТОМОБИЛЬНЫХ СУЩНОСТЕЙ")
    print("="*70)
    
    try:
        # Инициализация системы
        recognizer = AdvancedCarEntityRecognizer("unique_values_final.json")
        processor = CarQueryProcessor(recognizer)
        
        print("✅ Система успешно инициализирована!")
        
        # Тестовые запросы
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
        print("="*70)
        
        # Обработка запросов
        results = processor.process_batch_queries(test_queries)
        
        # Вывод результатов
        print_results(results)
        
        # Статистика
        print(f"\n{'='*70}")
        print("📊 СТАТИСТИКА ОБРАБОТКИ:")
        print('='*70)
        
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
        
        print(f"\n🎉 ДЕМОНСТРАЦИЯ ЗАВЕРШЕНА!")
        
    except Exception as e:
        print(f"❌ КРИТИЧЕСКАЯ ОШИБКА: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
