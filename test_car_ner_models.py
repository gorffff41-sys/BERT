#!/usr/bin/env python3
"""
Единый файл для тестирования всех обученных моделей Car NER системы
Комплексная оценка качества и производительности
"""

import os
import sys
import json
import torch
import time
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Tuple
import warnings
warnings.filterwarnings("ignore")

# Отключаем TensorFlow
os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["USE_TF"] = "0"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

class CarNERTester:
    """Класс для тестирования всех обученных моделей Car NER системы"""
    
    def __init__(self):
        self.device = self.setup_device()
        self.test_queries = self.load_test_queries()
        self.models = {}
        self.results = {}
        
    def setup_device(self):
        """Настройка устройства для тестирования"""
        if torch.cuda.is_available():
            device = "cuda"
            gpu_name = torch.cuda.get_device_name(0)
            gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
            print(f"🚀 GPU обнаружен: {gpu_name} ({gpu_memory:.1f} GB)")
        else:
            device = "cpu"
            print("⚠️  GPU не обнаружен, используется CPU")
        
        print(f"🔧 Устройство для тестирования: {device}")
        return device
    
    def load_test_queries(self):
        """Загрузка тестовых запросов"""
        test_queries = [
            # Простые запросы
            {
                "query": "Ищу BMW X5 2022 года",
                "expected": {
                    "CAR_BRAND": ["BMW"],
                    "CAR_MODEL": ["X5"],
                    "CAR_YEAR": ["2022"]
                },
                "category": "simple"
            },
            {
                "query": "Хочу Toyota Camry красного цвета",
                "expected": {
                    "CAR_BRAND": ["Toyota"],
                    "CAR_MODEL": ["Camry"],
                    "CAR_COLOR": ["красный"]
                },
                "category": "simple"
            },
            {
                "query": "Продаю Audi A4 с автоматом",
                "expected": {
                    "CAR_BRAND": ["Audi"],
                    "CAR_MODEL": ["A4"],
                    "GEARBOX_TYPE": ["автомат"]
                },
                "category": "simple"
            },
            
            # Сложные запросы
            {
                "query": "Ищу BMW X5 2022-2024 года с пробегом 50-100 тыс км за 3-5 млн рублей",
                "expected": {
                    "CAR_BRAND": ["BMW"],
                    "CAR_MODEL": ["X5"],
                    "CAR_YEAR": ["2022", "2024"],
                    "MILEAGE": ["50000", "100000"],
                    "PRICE": ["3000000", "5000000"]
                },
                "category": "complex"
            },
            {
                "query": "Нужен красный седан с автоматом, пробег до 50к, бюджет 1.5-2 млн",
                "expected": {
                    "CAR_COLOR": ["красный"],
                    "BODY_TYPE": ["седан"],
                    "GEARBOX_TYPE": ["автомат"],
                    "MILEAGE": ["50000"],
                    "PRICE": ["1500000", "2000000"]
                },
                "category": "complex"
            },
            {
                "query": "Продаю Toyota Camry 2019 года, пробег 80 тысяч, состояние отличное",
                "expected": {
                    "CAR_BRAND": ["Toyota"],
                    "CAR_MODEL": ["Camry"],
                    "CAR_YEAR": ["2019"],
                    "MILEAGE": ["80000"],
                    "CONDITION": ["отличное"]
                },
                "category": "complex"
            },
            
            # Кириллические запросы
            {
                "query": "Нужен бмв х5 2022, новый, 0 км, цена до 6 млн",
                "expected": {
                    "CAR_BRAND": ["BMW"],
                    "CAR_MODEL": ["X5"],
                    "CAR_YEAR": ["2022"],
                    "MILEAGE": ["0"],
                    "PRICE": ["6000000"]
                },
                "category": "cyrillic"
            },
            {
                "query": "Ищу мерседес с-класс с дизельным двигателем, год от 2020",
                "expected": {
                    "CAR_BRAND": ["Mercedes"],
                    "CAR_MODEL": ["C-Class"],
                    "ENGINE_TYPE": ["дизель"],
                    "CAR_YEAR": ["2020"]
                },
                "category": "cyrillic"
            },
            {
                "query": "Хочу тойота камри с полным приводом",
                "expected": {
                    "CAR_BRAND": ["Toyota"],
                    "CAR_MODEL": ["Camry"],
                    "DRIVETRAIN": ["полный"]
                },
                "category": "cyrillic"
            },
            
            # Запросы с характеристиками
            {
                "query": "Ищу белый седан с бензиновым двигателем и механической КПП",
                "expected": {
                    "CAR_COLOR": ["белый"],
                    "BODY_TYPE": ["седан"],
                    "ENGINE_TYPE": ["бензин"],
                    "GEARBOX_TYPE": ["механика"]
                },
                "category": "characteristics"
            },
            {
                "query": "Нужен кроссовер с гибридным двигателем в Москве",
                "expected": {
                    "BODY_TYPE": ["кроссовер"],
                    "ENGINE_TYPE": ["гибрид"],
                    "CITY": ["Москва"]
                },
                "category": "characteristics"
            },
            {
                "query": "Продаю черный внедорожник с 4 дверями и правым рулем",
                "expected": {
                    "CAR_COLOR": ["черный"],
                    "BODY_TYPE": ["внедорожник"],
                    "DOORS": ["4"],
                    "WHEEL_TYPE": ["правый"]
                },
                "category": "characteristics"
            },
            
            # Запросы с ценами и пробегом
            {
                "query": "Бюджет до 2 млн рублей, пробег не более 100 тысяч км",
                "expected": {
                    "PRICE": ["2000000"],
                    "MILEAGE": ["100000"]
                },
                "category": "numeric"
            },
            {
                "query": "Цена от 1.5 до 3 млн, год выпуска 2020-2023",
                "expected": {
                    "PRICE": ["1500000", "3000000"],
                    "CAR_YEAR": ["2020", "2023"]
                },
                "category": "numeric"
            },
            
            # Сложные комбинации
            {
                "query": "Ищу серебристый BMW X6 2023 года с пробегом 30к, автомат, полный привод, 5 дверей, 1 владелец",
                "expected": {
                    "CAR_COLOR": ["серебристый"],
                    "CAR_BRAND": ["BMW"],
                    "CAR_MODEL": ["X6"],
                    "CAR_YEAR": ["2023"],
                    "MILEAGE": ["30000"],
                    "GEARBOX_TYPE": ["автомат"],
                    "DRIVETRAIN": ["полный"],
                    "DOORS": ["5"],
                    "OWNERS": ["1"]
                },
                "category": "complex_combination"
            }
        ]
        
        print(f"📝 Загружено {len(test_queries)} тестовых запросов")
        return test_queries
    
    def load_model(self, model_path: str, model_name: str):
        """Загрузка модели"""
        try:
            from transformers import AutoTokenizer, AutoModelForTokenClassification
            
            print(f"📥 Загрузка модели {model_name} из {model_path}...")
            
            if not Path(model_path).exists():
                print(f"❌ Модель {model_name} не найдена в {model_path}")
                return None, None
            
            tokenizer = AutoTokenizer.from_pretrained(model_path)
            model = AutoModelForTokenClassification.from_pretrained(model_path)
            
            model.to(self.device)
            model.eval()
            
            print(f"✅ Модель {model_name} загружена успешно")
            return model, tokenizer
            
        except Exception as e:
            print(f"❌ Ошибка загрузки модели {model_name}: {e}")
            return None, None
    
    def predict_entities(self, model, tokenizer, text: str) -> Dict[str, List[str]]:
        """Предсказание сущностей для текста"""
        try:
            # Токенизация
            inputs = tokenizer(
                text, 
                return_tensors="pt", 
                padding=True, 
                truncation=True, 
                max_length=256
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            # Предсказание
            with torch.no_grad():
                outputs = model(**inputs)
                predictions = torch.argmax(outputs.logits, dim=-1)
            
            # Декодирование токенов
            tokens = tokenizer.convert_ids_to_tokens(inputs['input_ids'][0])
            labels = predictions[0].cpu().numpy()
            
            # Маппинг ID к типам сущностей
            id_to_label = {
                0: "O", 1: "CAR_BRAND", 2: "CAR_MODEL", 3: "CAR_YEAR",
                4: "ENGINE_TYPE", 5: "GEARBOX_TYPE", 6: "DRIVETRAIN",
                7: "BODY_TYPE", 8: "CAR_COLOR", 9: "CITY",
                10: "PRICE", 11: "MILEAGE", 12: "DOORS",
                13: "WHEEL_TYPE", 14: "OWNERS", 15: "CONDITION"
            }
            
            # Извлечение сущностей
            entities = {}
            current_entity = None
            current_tokens = []
            
            for i, (token, label_id) in enumerate(zip(tokens, labels)):
                if token in ['[CLS]', '[SEP]', '[PAD]']:
                    continue
                
                label = id_to_label.get(label_id, "O")
                
                if label != "O":
                    if current_entity != label:
                        # Сохраняем предыдущую сущность
                        if current_entity and current_tokens:
                            entity_text = tokenizer.convert_tokens_to_string(current_tokens).strip()
                            if entity_text:
                                entities.setdefault(current_entity, []).append(entity_text)
                        
                        # Начинаем новую сущность
                        current_entity = label
                        current_tokens = [token]
                    else:
                        current_tokens.append(token)
                else:
                    # Сохраняем текущую сущность
                    if current_entity and current_tokens:
                        entity_text = tokenizer.convert_tokens_to_string(current_tokens).strip()
                        if entity_text:
                            entities.setdefault(current_entity, []).append(entity_text)
                    
                    current_entity = None
                    current_tokens = []
            
            # Сохраняем последнюю сущность
            if current_entity and current_tokens:
                entity_text = tokenizer.convert_tokens_to_string(current_tokens).strip()
                if entity_text:
                    entities.setdefault(current_entity, []).append(entity_text)
            
            return entities
            
        except Exception as e:
            print(f"❌ Ошибка предсказания: {e}")
            return {}
    
    def calculate_metrics(self, predicted: Dict[str, List[str]], expected: Dict[str, List[str]]) -> Dict[str, float]:
        """Расчет метрик качества"""
        all_entity_types = set(predicted.keys()) | set(expected.keys())
        
        total_precision = 0
        total_recall = 0
        total_f1 = 0
        valid_types = 0
        
        for entity_type in all_entity_types:
            pred_set = set(predicted.get(entity_type, []))
            exp_set = set(expected.get(entity_type, []))
            
            if len(exp_set) == 0 and len(pred_set) == 0:
                continue
            
            if len(exp_set) == 0:
                precision = 0
            else:
                precision = len(pred_set & exp_set) / len(pred_set) if len(pred_set) > 0 else 0
            
            if len(exp_set) == 0:
                recall = 1
            else:
                recall = len(pred_set & exp_set) / len(exp_set)
            
            if precision + recall == 0:
                f1 = 0
            else:
                f1 = 2 * precision * recall / (precision + recall)
            
            total_precision += precision
            total_recall += recall
            total_f1 += f1
            valid_types += 1
        
        if valid_types == 0:
            return {"precision": 0, "recall": 0, "f1": 0}
        
        return {
            "precision": total_precision / valid_types,
            "recall": total_recall / valid_types,
            "f1": total_f1 / valid_types
        }
    
    def test_model(self, model_name: str, model, tokenizer) -> Dict[str, Any]:
        """Тестирование одной модели"""
        print(f"\n🧪 ТЕСТИРОВАНИЕ МОДЕЛИ: {model_name}")
        print("=" * 60)
        
        results = {
            "model_name": model_name,
            "total_queries": len(self.test_queries),
            "category_results": {},
            "overall_metrics": {},
            "detailed_results": []
        }
        
        category_metrics = {}
        
        for i, test_case in enumerate(self.test_queries):
            query = test_case["query"]
            expected = test_case["expected"]
            category = test_case["category"]
            
            # Предсказание
            start_time = time.time()
            predicted = self.predict_entities(model, tokenizer, query)
            prediction_time = time.time() - start_time
            
            # Расчет метрик
            metrics = self.calculate_metrics(predicted, expected)
            
            # Сохранение результатов
            result = {
                "query": query,
                "category": category,
                "expected": expected,
                "predicted": predicted,
                "metrics": metrics,
                "prediction_time": prediction_time
            }
            results["detailed_results"].append(result)
            
            # Агрегация по категориям
            if category not in category_metrics:
                category_metrics[category] = {
                    "precision": [], "recall": [], "f1": [], "count": 0
                }
            
            category_metrics[category]["precision"].append(metrics["precision"])
            category_metrics[category]["recall"].append(metrics["recall"])
            category_metrics[category]["f1"].append(metrics["f1"])
            category_metrics[category]["count"] += 1
            
            # Вывод результата
            print(f"\n📝 Запрос {i+1}: {query}")
            print(f"🎯 Ожидалось: {expected}")
            print(f"🔍 Получено: {predicted}")
            print(f"📊 Метрики: P={metrics['precision']:.3f}, R={metrics['recall']:.3f}, F1={metrics['f1']:.3f}")
            print(f"⏱️  Время: {prediction_time:.3f}s")
        
        # Расчет общих метрик по категориям
        for category, metrics in category_metrics.items():
            results["category_results"][category] = {
                "precision": np.mean(metrics["precision"]),
                "recall": np.mean(metrics["recall"]),
                "f1": np.mean(metrics["f1"]),
                "count": metrics["count"]
            }
        
        # Общие метрики
        all_precision = [r["metrics"]["precision"] for r in results["detailed_results"]]
        all_recall = [r["metrics"]["recall"] for r in results["detailed_results"]]
        all_f1 = [r["metrics"]["f1"] for r in results["detailed_results"]]
        
        results["overall_metrics"] = {
            "precision": np.mean(all_precision),
            "recall": np.mean(all_recall),
            "f1": np.mean(all_f1),
            "avg_prediction_time": np.mean([r["prediction_time"] for r in results["detailed_results"]])
        }
        
        print(f"\n📊 ОБЩИЕ МЕТРИКИ МОДЕЛИ {model_name}:")
        print(f"   Precision: {results['overall_metrics']['precision']:.3f}")
        print(f"   Recall: {results['overall_metrics']['recall']:.3f}")
        print(f"   F1-score: {results['overall_metrics']['f1']:.3f}")
        print(f"   Среднее время: {results['overall_metrics']['avg_prediction_time']:.3f}s")
        
        return results
    
    def compare_models(self, results: Dict[str, Dict[str, Any]]):
        """Сравнение моделей"""
        print(f"\n📊 СРАВНЕНИЕ МОДЕЛЕЙ")
        print("=" * 80)
        
        # Создание таблицы сравнения
        print(f"{'Модель':<30} {'Precision':<12} {'Recall':<12} {'F1-score':<12} {'Время (s)':<12}")
        print("-" * 80)
        
        for model_name, result in results.items():
            metrics = result["overall_metrics"]
            print(f"{model_name:<30} {metrics['precision']:<12.3f} {metrics['recall']:<12.3f} {metrics['f1']:<12.3f} {metrics['avg_prediction_time']:<12.3f}")
        
        # Лучшая модель по F1-score
        best_model = max(results.items(), key=lambda x: x[1]["overall_metrics"]["f1"])
        print(f"\n🏆 Лучшая модель по F1-score: {best_model[0]} (F1={best_model[1]['overall_metrics']['f1']:.3f})")
        
        # Анализ по категориям
        print(f"\n📈 АНАЛИЗ ПО КАТЕГОРИЯМ:")
        categories = set()
        for result in results.values():
            categories.update(result["category_results"].keys())
        
        for category in sorted(categories):
            print(f"\n📂 Категория: {category}")
            print(f"{'Модель':<30} {'F1-score':<12}")
            print("-" * 45)
            
            category_results = []
            for model_name, result in results.items():
                if category in result["category_results"]:
                    f1 = result["category_results"][category]["f1"]
                    category_results.append((model_name, f1))
                    print(f"{model_name:<30} {f1:<12.3f}")
            
            if category_results:
                best_in_category = max(category_results, key=lambda x: x[1])
                print(f"🏆 Лучшая в категории: {best_in_category[0]} (F1={best_in_category[1]:.3f})")
    
    def save_results(self, results: Dict[str, Dict[str, Any]]):
        """Сохранение результатов"""
        print(f"\n💾 СОХРАНЕНИЕ РЕЗУЛЬТАТОВ")
        print("=" * 50)
        
        # Сохранение детальных результатов
        with open("test_results_detailed.json", "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        
        # Создание краткого отчета
        summary = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "device": self.device,
            "total_queries": len(self.test_queries),
            "models_tested": list(results.keys()),
            "overall_comparison": {}
        }
        
        for model_name, result in results.items():
            summary["overall_comparison"][model_name] = result["overall_metrics"]
        
        with open("test_results_summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        
        print("✅ Результаты сохранены:")
        print("   - test_results_detailed.json (детальные результаты)")
        print("   - test_results_summary.json (краткий отчет)")
    
    def run_comprehensive_testing(self):
        """Запуск комплексного тестирования"""
        print("🧪 КОМПЛЕКСНОЕ ТЕСТИРОВАНИЕ МОДЕЛЕЙ CAR NER СИСТЕМЫ")
        print("=" * 80)
        print(f"⏰ Время начала: {time.strftime('%Y-%m-%d %H:%M:%S')}")
        print("=" * 80)
        
        start_time = time.time()
        
        # Список моделей для тестирования
        models_to_test = [
            ("final-car-ner-model", "Основная модель"),
            ("characteristics-car-ner-model", "Модель характеристик"),
            ("contrastive-enhanced-model", "Контрастивная модель"),
            ("cyrillic-enhanced-model", "Кириллическая модель")
        ]
        
        results = {}
        
        for model_path, model_name in models_to_test:
            # Загрузка модели
            model, tokenizer = self.load_model(model_path, model_name)
            
            if model and tokenizer:
                # Тестирование модели
                result = self.test_model(model_name, model, tokenizer)
                results[model_name] = result
            else:
                print(f"⚠️  Пропуск модели {model_name} - не удалось загрузить")
        
        if not results:
            print("❌ Не удалось загрузить ни одной модели для тестирования")
            return False
        
        # Сравнение моделей
        self.compare_models(results)
        
        # Сохранение результатов
        self.save_results(results)
        
        # Итоговая статистика
        end_time = time.time()
        duration = end_time - start_time
        
        print(f"\n" + "=" * 80)
        print("🏁 ИТОГОВАЯ СТАТИСТИКА ТЕСТИРОВАНИЯ")
        print("=" * 80)
        print(f"⏱️  Общее время тестирования: {duration/60:.1f} минут")
        print(f"🔧 Устройство: {self.device}")
        print(f"📝 Протестировано запросов: {len(self.test_queries)}")
        print(f"🤖 Протестировано моделей: {len(results)}")
        
        # Лучшая модель
        if results:
            best_model = max(results.items(), key=lambda x: x[1]["overall_metrics"]["f1"])
            print(f"🏆 Лучшая модель: {best_model[0]} (F1={best_model[1]['overall_metrics']['f1']:.3f})")
        
        print("=" * 80)
        
        return True

def main():
    """Главная функция"""
    print("🧪 CAR NER SYSTEM - COMPREHENSIVE MODEL TESTING")
    print("=" * 60)
    
    tester = CarNERTester()
    
    try:
        success = tester.run_comprehensive_testing()
        
        if success:
            print("\n🎉 ТЕСТИРОВАНИЕ ЗАВЕРШЕНО УСПЕШНО!")
            print("📊 Результаты сохранены в JSON файлах")
        else:
            print("\n❌ ТЕСТИРОВАНИЕ ЗАВЕРШЕНО С ОШИБКАМИ")
            
    except KeyboardInterrupt:
        print("\n⏹️  Тестирование прервано пользователем")
    except Exception as e:
        print(f"\n❌ Критическая ошибка: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
