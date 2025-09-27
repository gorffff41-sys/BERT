#!/usr/bin/env python3
"""
Финальная валидация с критически исправленной системой
"""

import json
import time
from datetime import datetime
from typing import Dict, List, Any
import numpy as np

# Импорт исправленной системы
from critical_fixes_system import CriticalFixesCarNERSystem

# Тестовые запросы из предыдущей валидации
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
    }
]

class FixedCarNERValidator:
    """Валидатор для исправленной системы"""
    
    def __init__(self, car_ner_system):
        self.system = car_ner_system
        self.results = []
    
    def run_validation(self, test_cases):
        """Запуск валидации на всех тестовых случаях"""
        print("🚀 ЗАПУСК ФИНАЛЬНОЙ ВАЛИДАЦИИ С ИСПРАВЛЕННОЙ СИСТЕМОЙ")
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
        print("📊 ИТОГИ ФИНАЛЬНОЙ ВАЛИДАЦИИ")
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

def run_final_validation():
    """Запуск финальной валидации с исправленной системой"""
    
    print("🚀 ЗАПУСК ФИНАЛЬНОЙ ВАЛИДАЦИИ С КРИТИЧЕСКИМИ ИСПРАВЛЕНИЯМИ")
    print("=" * 60)
    
    # Инициализация исправленной системы
    try:
        system = CriticalFixesCarNERSystem("unique_values_final.json")
    except Exception as e:
        print(f"❌ Ошибка инициализации: {e}")
        return
    
    # Создаем валидатор
    validator = FixedCarNERValidator(system)
    
    # Запускаем валидацию
    results = validator.run_validation(TEST_QUERIES)
    
    # Анализ результатов
    total_cases = len(results)
    correct_cases = sum(1 for r in results if r['is_correct'])
    accuracy = (correct_cases / total_cases) * 100
    
    print(f"\n🎯 ИТОГОВАЯ ТОЧНОСТЬ: {accuracy:.2f}%")
    
    if accuracy >= 90:
        print("✅ СИСТЕМА ГОТОВА К PRODUCTION!")
    elif accuracy >= 70:
        print("⚠️  СИСТЕМА ПОКАЗЫВАЕТ ХОРОШИЕ РЕЗУЛЬТАТЫ, НО ТРЕБУЕТ ДОРАБОТОК")
    else:
        print("❌ ТРЕБУЕТСЯ ДОПОЛНИТЕЛЬНАЯ ДОРАБОТКА")
    
    # Сохранение отчета
    report = {
        'summary': {
            'total_cases': total_cases,
            'correct_cases': correct_cases,
            'accuracy': accuracy
        },
        'detailed_results': results,
        'entity_statistics': validator.calculate_entity_statistics(),
        'timestamp': str(datetime.now())
    }
    
    with open('final_validation_report_fixed.json', 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    
    print(f"\n📄 Финальный отчет сохранен в final_validation_report_fixed.json")
    
    return results, report

if __name__ == "__main__":
    run_final_validation()
