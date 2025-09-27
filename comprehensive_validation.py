#!/usr/bin/env python3
"""
Комплексная валидация Car NER системы с большим пулом тестовых запросов
"""

import json
import time
from datetime import datetime
from typing import Dict, List, Any
import numpy as np

# Большой тестовый набор данных
TEST_QUERIES = [
    {
        "query": "Ищу BMW X5 2022-2024 года с пробегом 50-100 тыс км за 3-5 млн рублей",
        "expected_entities": {
            "CAR_BRAND": ["BMW"],
            "CAR_MODEL": ["X5"],
            "CAR_YEAR": ["2022", "2024"],
            "MILEAGE_RANGE": {"min": 50000, "max": 100000},
            "PRICE_RANGE": {"min": 3000000, "max": 5000000},
            "INTENT": "buy",
            "CONDITION": "unknown"
        }
    },
    {
        "query": "Нужен красный седан с автоматом, пробег до 50к, бюджет 1.5-2 млн",
        "expected_entities": {
            "CAR_COLOR": ["красный"],
            "BODY_TYPE": ["седан"],
            "GEARBOX_TYPE": ["автомат"],
            "MILEAGE_RANGE": {"max": 50000},
            "PRICE_RANGE": {"min": 1500000, "max": 2000000},
            "INTENT": "buy",
            "CONDITION": "unknown"
        }
    },
    {
        "query": "Продаю Toyota Camry 2019 года, пробег 80 тысяч, состояние отличное",
        "expected_entities": {
            "CAR_BRAND": ["Toyota"],
            "CAR_MODEL": ["Camry"],
            "CAR_YEAR": ["2019"],
            "MILEAGE": [80000],
            "CAR_CONDITION": ["отличное"],
            "INTENT": "sell",
            "CONDITION": "used"
        }
    },
    {
        "query": "Хочу купить Audi A4 в Москве за 2 миллиона рублей",
        "expected_entities": {
            "CAR_BRAND": ["Audi"],
            "CAR_MODEL": ["A4"],
            "LOCATION": ["Москве"],
            "PRICE": [2000000],
            "INTENT": "buy",
            "CONDITION": "unknown"
        }
    },
    {
        "query": "Ищу Volkswagen Golf с дизельным двигателем, год от 2020",
        "expected_entities": {
            "CAR_BRAND": ["Volkswagen"],
            "CAR_MODEL": ["Golf"],
            "ENGINE_TYPE": ["дизель"],
            "YEAR_RANGE": {"min": 2020},
            "INTENT": "buy",
            "CONDITION": "unknown"
        }
    },
    {
        "query": "Продается Honda Civic 2020 года, состояние отличное, пробег 30к",
        "expected_entities": {
            "CAR_BRAND": ["Honda"],
            "CAR_MODEL": ["Civic"],
            "CAR_YEAR": ["2020"],
            "MILEAGE": [30000],
            "CAR_CONDITION": ["отличное"],
            "INTENT": "sell",
            "CONDITION": "used"
        }
    },
    {
        "query": "Нужен новый Mercedes-Benz C-Class с пробегом 0 км",
        "expected_entities": {
            "CAR_BRAND": ["Mercedes-Benz"],
            "CAR_MODEL": ["C-Class"],
            "MILEAGE": [0],
            "INTENT": "buy",
            "CONDITION": "new"
        }
    },
    {
        "query": "Ищу б/у Ford Focus в Санкт-Петербурге, бюджет до 800 тысяч",
        "expected_entities": {
            "CAR_BRAND": ["Ford"],
            "CAR_MODEL": ["Focus"],
            "LOCATION": ["Санкт-Петербурге"],
            "PRICE_RANGE": {"max": 800000},
            "INTENT": "buy",
            "CONDITION": "used"
        }
    },
    {
        "query": "Продаю Lexus RX 2018 года, полный привод, автомат",
        "expected_entities": {
            "CAR_BRAND": ["Lexus"],
            "CAR_MODEL": ["RX"],
            "CAR_YEAR": ["2018"],
            "DRIVETRAIN": ["полный"],
            "GEARBOX_TYPE": ["автомат"],
            "INTENT": "sell",
            "CONDITION": "used"
        }
    },
    {
        "query": "Хочу купить Tesla Model 3, электрический двигатель",
        "expected_entities": {
            "CAR_BRAND": ["Tesla"],
            "CAR_MODEL": ["Model 3"],
            "ENGINE_TYPE": ["электрический"],
            "INTENT": "buy",
            "CONDITION": "unknown"
        }
    },
    {
        "query": "Ищу черный BMW X6 2023 года с пробегом не более 30 тыс км за 4 млн в Краснодаре",
        "expected_entities": {
            "CAR_COLOR": ["черный"],
            "CAR_BRAND": ["BMW"],
            "CAR_MODEL": ["X6"],
            "CAR_YEAR": ["2023"],
            "MILEAGE_RANGE": {"max": 30000},
            "PRICE": [4000000],
            "LOCATION": ["Краснодаре"],
            "INTENT": "buy",
            "CONDITION": "unknown"
        }
    },
    {
        "query": "Продаю белую Audi Q7 2021 г.в., полный привод, автомат, пробег 45тыс, цена 3.8млн",
        "expected_entities": {
            "CAR_COLOR": ["белый"],
            "CAR_BRAND": ["Audi"],
            "CAR_MODEL": ["Q7"],
            "CAR_YEAR": ["2021"],
            "DRIVETRAIN": ["полный"],
            "GEARBOX_TYPE": ["автомат"],
            "MILEAGE": [45000],
            "PRICE": [3800000],
            "INTENT": "sell",
            "CONDITION": "used"
        }
    },
    {
        "query": "Нужен гибридный кроссовер 2022+ года, бюджет до 2.5 ляма, цвет любой кроме черного",
        "expected_entities": {
            "ENGINE_TYPE": ["гибрид"],
            "BODY_TYPE": ["кроссовер"],
            "YEAR_RANGE": {"min": 2022},
            "PRICE_RANGE": {"max": 2500000},
            "CAR_COLOR": ["не черный"],
            "INTENT": "buy",
            "CONDITION": "unknown"
        }
    },
    {
        "query": "Срочно куплю Mercedes E-class 2019-2021, пробег до 100к, цена договорная",
        "expected_entities": {
            "CAR_BRAND": ["Mercedes"],
            "CAR_MODEL": ["E-class"],
            "YEAR_RANGE": {"min": 2019, "max": 2021},
            "MILEAGE_RANGE": {"max": 100000},
            "INTENT": "buy",
            "CONDITION": "used",
            "URGENCY": ["срочно"]
        }
    },
    {
        "query": "Ищу ауди а4 2020 года, пробег до 60к, цвет белый",
        "expected_entities": {
            "CAR_BRAND": ["Audi"],
            "CAR_MODEL": ["A4"],
            "CAR_YEAR": ["2020"],
            "MILEAGE_RANGE": {"max": 60000},
            "CAR_COLOR": ["белый"],
            "INTENT": "buy",
            "CONDITION": "used"
        }
    },
    {
        "query": "Хочу бмв х5 2022, новый, 0 км, цена до 6 млн",
        "expected_entities": {
            "CAR_BRAND": ["BMW"],
            "CAR_MODEL": ["X5"],
            "CAR_YEAR": ["2022"],
            "MILEAGE": [0],
            "PRICE_RANGE": {"max": 6000000},
            "INTENT": "buy",
            "CONDITION": "new"
        }
    },
    {
        "query": "Продам тойота камри 2018, механика, передний привод, пробег 120ткм",
        "expected_entities": {
            "CAR_BRAND": ["Toyota"],
            "CAR_MODEL": ["Camry"],
            "CAR_YEAR": ["2018"],
            "GEARBOX_TYPE": ["механика"],
            "DRIVETRAIN": ["передний"],
            "MILEAGE": [120000],
            "INTENT": "sell",
            "CONDITION": "used"
        }
    },
    {
        "query": "Ищу авто за 1.5 миллиона рублей",
        "expected_entities": {
            "PRICE": [1500000],
            "INTENT": "buy",
            "CONDITION": "unknown"
        }
    },
    {
        "query": "Бюджет 850 тыс руб",
        "expected_entities": {
            "PRICE": [850000],
            "INTENT": "buy",
            "CONDITION": "unknown"
        }
    },
    {
        "query": "Цена до 900к",
        "expected_entities": {
            "PRICE_RANGE": {"max": 900000},
            "INTENT": "buy",
            "CONDITION": "unknown"
        }
    },
    {
        "query": "Пробег не более 50 тысяч км",
        "expected_entities": {
            "MILEAGE_RANGE": {"max": 50000},
            "INTENT": "buy",
            "CONDITION": "used"
        }
    },
    {
        "query": "С пробегом 80к",
        "expected_entities": {
            "MILEAGE": [80000],
            "CONDITION": "used"
        }
    },
    {
        "query": "Пробег от 30 до 70 тыс",
        "expected_entities": {
            "MILEAGE_RANGE": {"min": 30000, "max": 70000},
            "CONDITION": "used"
        }
    },
    {
        "query": "Ищу в Москве б/у Volkswagen Tiguan 2019-2021 года с пробегом до 50ткм за 1.8-2.2 млн",
        "expected_entities": {
            "LOCATION": ["Москве"],
            "CONDITION": "used",
            "CAR_BRAND": ["Volkswagen"],
            "CAR_MODEL": ["Tiguan"],
            "YEAR_RANGE": {"min": 2019, "max": 2021},
            "MILEAGE_RANGE": {"max": 50000},
            "PRICE_RANGE": {"min": 1800000, "max": 2200000},
            "INTENT": "buy"
        }
    },
    {
        "query": "Продам в СПб новый Hyundai Solaris 2024, АКПП, передний привод, 0 км",
        "expected_entities": {
            "LOCATION": ["СПб"],
            "CONDITION": "new",
            "CAR_BRAND": ["Hyundai"],
            "CAR_MODEL": ["Solaris"],
            "CAR_YEAR": ["2024"],
            "GEARBOX_TYPE": ["автомат"],
            "DRIVETRAIN": ["передний"],
            "MILEAGE": [0],
            "INTENT": "sell"
        }
    }
]

# Дополнительные сложные кейсы
EXTENDED_TEST_CASES = [
    {
        "query": "Ищу Haval Jolion 2023 года, гибрид, полный привод",
        "expected_entities": {
            "CAR_BRAND": ["Haval"],
            "CAR_MODEL": ["Jolion"],
            "CAR_YEAR": ["2023"],
            "ENGINE_TYPE": ["гибрид"],
            "DRIVETRAIN": ["полный"],
            "INTENT": "buy",
            "CONDITION": "unknown"
        }
    },
    {
        "query": "Продам Geely Atlas 2022, бензин, автомат, пробег 25тыс",
        "expected_entities": {
            "CAR_BRAND": ["Geely"],
            "CAR_MODEL": ["Atlas"],
            "CAR_YEAR": ["2022"],
            "ENGINE_TYPE": ["бензин"],
            "GEARBOX_TYPE": ["автомат"],
            "MILEAGE": [25000],
            "INTENT": "sell",
            "CONDITION": "used"
        }
    },
    {
        "query": "Нужен BMW 3 series 2020 года, цвет синий",
        "expected_entities": {
            "CAR_BRAND": ["BMW"],
            "CAR_MODEL": ["3 series"],
            "CAR_YEAR": ["2020"],
            "CAR_COLOR": ["синий"],
            "INTENT": "buy",
            "CONDITION": "unknown"
        }
    },
    {
        "query": "Ищу Mercedes-Benz GLE 2023, новый, полный привод",
        "expected_entities": {
            "CAR_BRAND": ["Mercedes-Benz"],
            "CAR_MODEL": ["GLE"],
            "CAR_YEAR": ["2023"],
            "DRIVETRAIN": ["полный"],
            "INTENT": "buy",
            "CONDITION": "new"
        }
    },
    {
        "query": "Хочу универсал Skoda Octavia 2021 года",
        "expected_entities": {
            "BODY_TYPE": ["универсал"],
            "CAR_BRAND": ["Skoda"],
            "CAR_MODEL": ["Octavia"],
            "CAR_YEAR": ["2021"],
            "INTENT": "buy",
            "CONDITION": "unknown"
        }
    },
    {
        "query": "Продаю кроссовер Kia Sportage 2019, 4WD",
        "expected_entities": {
            "BODY_TYPE": ["кроссовер"],
            "CAR_BRAND": ["Kia"],
            "CAR_MODEL": ["Sportage"],
            "CAR_YEAR": ["2019"],
            "DRIVETRAIN": ["полный"],
            "INTENT": "sell",
            "CONDITION": "used"
        }
    },
    {
        "query": "Ищу автомобиль с кожаным салоном, климат-контролем и парктроником",
        "expected_entities": {
            "CAR_FEATURES": ["кожаный салон", "климат-контроль", "парктроник"],
            "INTENT": "buy",
            "CONDITION": "unknown"
        }
    },
    {
        "query": "Продаю машину с панорамной крышей, камерой 360 и подогревом сидений",
        "expected_entities": {
            "CAR_FEATURES": ["панорамная крыша", "камера 360", "подогрев сидений"],
            "INTENT": "sell",
            "CONDITION": "used"
        }
    },
    {
        "query": "Авто с пробегом 100000+ км не предлагать",
        "expected_entities": {
            "MILEAGE_RANGE": {"max": 100000},
            "CONDITION": "used",
            "INTENT": "buy"
        }
    },
    {
        "query": "Рассмотрю варианты от 2015 года и новее",
        "expected_entities": {
            "YEAR_RANGE": {"min": 2015},
            "INTENT": "buy",
            "CONDITION": "used"
        }
    },
    {
        "query": "Не интересуют автомобили красного и желтого цвета",
        "expected_entities": {
            "CAR_COLOR": ["не красный", "не желтый"],
            "INTENT": "buy",
            "CONDITION": "unknown"
        }
    },
    {
        "query": "Исключительно с автоматом, механика не предлагать",
        "expected_entities": {
            "GEARBOX_TYPE": ["автомат"],
            "INTENT": "buy",
            "CONDITION": "unknown"
        }
    }
]

class CarNERValidator:
    """Валидатор для комплексного тестирования Car NER системы"""
    
    def __init__(self, car_ner_system):
        self.system = car_ner_system
        self.results = []
    
    def run_validation(self, test_cases):
        """Запуск валидации на всех тестовых случаях"""
        print("🚀 ЗАПУСК КОМПЛЕКСНОЙ ВАЛИДАЦИИ МОДЕЛИ")
        print("=" * 80)
        
        total_cases = len(test_cases)
        correct_predictions = 0
        
        for i, test_case in enumerate(test_cases, 1):
            print(f"\n📋 ТЕСТ КЕЙС {i}/{total_cases}")
            print(f"Запрос: {test_case['query']}")
            
            # Предсказание модели
            try:
                prediction = self.system.advanced_entity_recognition(test_case['query'])
                expected = test_case['expected_entities']
                
                # Сравнение результатов
                is_correct = self.compare_results(prediction, expected, i)
                
                if is_correct:
                    correct_predictions += 1
                
                self.results.append({
                    'query': test_case['query'],
                    'prediction': prediction,
                    'expected': expected,
                    'is_correct': is_correct
                })
                
            except Exception as e:
                print(f"❌ Ошибка при обработке: {e}")
                self.results.append({
                    'query': test_case['query'],
                    'prediction': None,
                    'expected': test_case['expected_entities'],
                    'is_correct': False,
                    'error': str(e)
                })
        
        # Статистика
        accuracy = (correct_predictions / total_cases) * 100
        self.print_summary(accuracy, total_cases, correct_predictions)
        
        return self.results
    
    def compare_results(self, prediction, expected, case_num):
        """Сравнение предсказанных и ожидаемых сущностей"""
        print("🔍 СРАВНЕНИЕ РЕЗУЛЬТАТОВ:")
        
        all_correct = True
        comparison_details = {}
        
        # Проверка каждой ожидаемой сущности
        for entity_type, expected_values in expected.items():
            if entity_type in prediction.get('normalized', {}):
                predicted_values = prediction['normalized'][entity_type]
                is_match = self.compare_entity_values(entity_type, predicted_values, expected_values)
                
                comparison_details[entity_type] = {
                    'expected': expected_values,
                    'predicted': predicted_values,
                    'match': is_match
                }
                
                if not is_match:
                    all_correct = False
                    print(f"   ❌ {entity_type}: ожидалось {expected_values}, получено {predicted_values}")
                else:
                    print(f"   ✅ {entity_type}: {expected_values}")
            else:
                # Сущность не найдена
                comparison_details[entity_type] = {
                    'expected': expected_values,
                    'predicted': None,
                    'match': False
                }
                all_correct = False
                print(f"   ❌ {entity_type}: ожидалось {expected_values}, не найдено")
        
        return all_correct
    
    def compare_entity_values(self, entity_type, predicted, expected):
        """Сравнение значений сущностей с учетом их типа"""
        if isinstance(expected, dict) and ('min' in expected or 'max' in expected):
            # Сравнение диапазонов
            return self.compare_ranges(predicted, expected)
        elif isinstance(expected, list):
            # Сравнение списков
            if isinstance(predicted, list):
                return set(predicted) == set(expected)
            else:
                return predicted in expected
        else:
            # Сравнение одиночных значений
            return predicted == expected
    
    def compare_ranges(self, predicted_range, expected_range):
        """Сравнение диапазонов значений"""
        if not isinstance(predicted_range, dict):
            return False
        
        for key in ['min', 'max']:
            if key in expected_range:
                if key not in predicted_range:
                    return False
                if abs(predicted_range[key] - expected_range[key]) > 0.01:  # Допуск для float
                    return False
        
        return True
    
    def print_summary(self, accuracy, total_cases, correct_cases):
        """Вывод итоговой статистики"""
        print("\n" + "=" * 80)
        print("📊 ИТОГИ ВАЛИДАЦИИ")
        print("=" * 80)
        print(f"✅ Правильно обработано: {correct_cases}/{total_cases}")
        print(f"📈 Точность: {accuracy:.2f}%")
        
        # Детальная статистика по типам сущностей
        entity_stats = self.calculate_entity_statistics()
        print(f"🏷️  Распознано типов сущностей: {len(entity_stats)}")
        
        for entity_type, stats in entity_stats.items():
            precision = (stats['correct'] / stats['total']) * 100 if stats['total'] > 0 else 0
            print(f"   {entity_type}: {stats['correct']}/{stats['total']} ({precision:.1f}%)")
    
    def calculate_entity_statistics(self):
        """Расчет статистики по типам сущностей"""
        entity_stats = {}
        
        for result in self.results:
            if result.get('error'):
                continue
                
            expected = result['expected']
            
            for entity_type in expected.keys():
                if entity_type not in entity_stats:
                    entity_stats[entity_type] = {'total': 0, 'correct': 0}
                
                entity_stats[entity_type]['total'] += 1
                
                # Проверяем, правильно ли распознана сущность
                if result['is_correct']:
                    entity_stats[entity_type]['correct'] += 1
                else:
                    # Проверяем частичную правильность
                    predicted = result['prediction'].get('normalized', {})
                    if entity_type in predicted:
                        if self.compare_entity_values(entity_type, predicted[entity_type], expected[entity_type]):
                            entity_stats[entity_type]['correct'] += 1
        
        return entity_stats
    
    def generate_detailed_report(self, output_file="validation_report.json"):
        """Генерация детального отчета"""
        report = {
            'summary': {
                'total_cases': len(self.results),
                'correct_cases': sum(1 for r in self.results if r['is_correct']),
                'accuracy': (sum(1 for r in self.results if r['is_correct']) / len(self.results)) * 100
            },
            'detailed_results': self.results,
            'entity_statistics': self.calculate_entity_statistics(),
            'timestamp': str(datetime.now())
        }
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        
        print(f"📄 Детальный отчет сохранен в {output_file}")
        return report

def run_comprehensive_validation(car_ner_system):
    """Запуск комплексной валидации системы"""
    
    # Объединяем все тестовые кейсы
    all_test_cases = TEST_QUERIES + EXTENDED_TEST_CASES
    
    # Создаем валидатор
    validator = CarNERValidator(car_ner_system)
    
    # Запускаем валидацию
    results = validator.run_validation(all_test_cases)
    
    # Генерируем отчет
    report = validator.generate_detailed_report()
    
    return results, report

def run_performance_tests(system):
    """Запуск тестов производительности"""
    print("\n⏱️  ТЕСТ ПРОИЗВОДИТЕЛЬНОСТИ")
    print("=" * 50)
    
    test_queries = [case["query"] for case in TEST_QUERIES[:10]]  # Первые 10 запросов
    
    start_time = time.time()
    
    for query in test_queries:
        system.advanced_entity_recognition(query)
    
    end_time = time.time()
    total_time = end_time - start_time
    avg_time = total_time / len(test_queries)
    
    print(f"   Всего запросов: {len(test_queries)}")
    print(f"   Общее время: {total_time:.2f} сек")
    print(f"   Среднее время на запрос: {avg_time*1000:.1f} мс")
    
    # Production требования: < 100 мс на запрос
    if avg_time * 1000 < 100:
        print("✅ Система удовлетворяет требованиям производительности")
    else:
        print("⚠️  Система не удовлетворяет требованиям производительности")

def main():
    """Основная функция для запуска комплексной валидации"""
    print("🚀 ЗАПУСК КОМПЛЕКСНОЙ ВАЛИДАЦИИ CAR NER СИСТЕМЫ")
    print("=" * 60)
    
    # Импорт системы
    try:
        from production_car_ner_system import ProductionCarNERSystem
        system = ProductionCarNERSystem("unique_values_final.json")
    except ImportError:
        from enhanced_car_ner_system_v2 import EnhancedCarNERSystem
        system = EnhancedCarNERSystem("unique_values_final.json")
    
    # Запуск валидации
    results, report = run_comprehensive_validation(system)
    
    # Запуск тестов производительности
    run_performance_tests(system)
    
    # Анализ результатов
    accuracy = report['summary']['accuracy']
    
    print(f"\n🎯 ИТОГОВАЯ ТОЧНОСТЬ: {accuracy:.2f}%")
    
    if accuracy >= 95:
        print("✅ СИСТЕМА ГОТОВА К PRODUCTION!")
    elif accuracy >= 85:
        print("⚠️  СИСТЕМА ТРЕБУЕТ НЕБОЛЬШИХ ДОРАБОТОК")
    else:
        print("❌ ТРЕБУЕТСЯ СЕРЬЕЗНАЯ ДОРАБОТКА")
    
    # Сохранение отчета
    with open('final_validation_report.json', 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    
    print(f"\n📄 Финальный отчет сохранен в final_validation_report.json")

if __name__ == "__main__":
    main()
