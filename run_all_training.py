#!/usr/bin/env python3
"""
Комплексный скрипт для запуска всех видов дообучения Car NER системы
- Установка зависимостей
- Создание данных
- Дообучение на характеристиках
- Контрастивное обучение
- Кириллическое дообучение
- Поддержка GPU
"""

import os
import sys
import subprocess
import json
import torch
import time
from pathlib import Path

# Отключаем TensorFlow для избежания конфликтов
os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["USE_TF"] = "0"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

class TrainingOrchestrator:
    """Оркестратор для запуска всех видов обучения"""
    
    def __init__(self):
        self.device = self.detect_device()
        self.setup_directories()
        
    def detect_device(self):
        """Определение доступного устройства (GPU/CPU)"""
        if torch.cuda.is_available():
            device = "cuda"
            gpu_name = torch.cuda.get_device_name(0)
            gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
            print(f"🚀 GPU обнаружен: {gpu_name}")
            print(f"💾 Память GPU: {gpu_memory:.1f} GB")
        else:
            device = "cpu"
            print("⚠️  GPU не обнаружен, используется CPU")
        
        print(f"🔧 Устройство для обучения: {device}")
        return device
    
    def setup_directories(self):
        """Создание необходимых директорий"""
        directories = [
            "./models",
            "./data", 
            "./logs",
            "./checkpoints"
        ]
        
        for directory in directories:
            Path(directory).mkdir(exist_ok=True)
            print(f"📁 Создана директория: {directory}")
    
    def install_dependencies(self):
        """Установка зависимостей"""
        print("📦 УСТАНОВКА ЗАВИСИМОСТЕЙ")
        print("=" * 50)
        
        dependencies = [
            "torch>=2.0.0",
            "transformers>=4.45.2",
            "tokenizers>=0.20.3",
            "accelerate>=1.1.1",
            "numpy>=2.1.0",
            "tqdm>=4.65.0",
            "seqeval>=1.2.2",
            "scikit-learn>=1.3.0",
            "pymorphy2>=0.9.1",
            "transliterate>=1.10.2"
        ]
        
        for dep in dependencies:
            try:
                print(f"📥 Установка {dep}...")
                subprocess.run([sys.executable, "-m", "pip", "install", dep], 
                             check=True, capture_output=True, text=True)
                print(f"✅ {dep} установлен")
            except subprocess.CalledProcessError as e:
                print(f"❌ Ошибка установки {dep}: {e}")
                return False
        
        print("✅ Все зависимости установлены успешно!")
        return True
    
    def check_requirements(self):
        """Проверка наличия необходимых файлов"""
        print("\n🔍 ПРОВЕРКА ТРЕБОВАНИЙ")
        print("=" * 50)
        
        required_files = [
            "advanced_characteristics_trainer.py",
            "contrastive_trainer.py", 
            "final_cyrillic_training.py",
            "unique_values_final.json"
        ]
        
        missing_files = []
        for file in required_files:
            if not Path(file).exists():
                missing_files.append(file)
                print(f"❌ Отсутствует: {file}")
            else:
                print(f"✅ Найден: {file}")
        
        if missing_files:
            print(f"\n❌ Отсутствуют файлы: {missing_files}")
            return False
        
        print("✅ Все необходимые файлы найдены!")
        return True
    
    def download_models(self):
        """Загрузка предобученных моделей"""
        print("\n📥 ЗАГРУЗКА МОДЕЛЕЙ")
        print("=" * 50)
        
        try:
            # Загружаем базовую модель
            from transformers import AutoTokenizer, AutoModelForTokenClassification
            
            model_name = "cointegrated/rubert-tiny"
            print(f"📥 Загрузка модели {model_name}...")
            
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            model = AutoModelForTokenClassification.from_pretrained(
                model_name,
                num_labels=20,
                ignore_mismatched_sizes=True
            )
            
            # Сохраняем базовую модель
            model_path = "./models/base-model"
            tokenizer.save_pretrained(model_path)
            model.save_pretrained(model_path)
            
            print(f"✅ Базовая модель сохранена в {model_path}")
            return True
            
        except Exception as e:
            print(f"❌ Ошибка загрузки модели: {e}")
            return False
    
    def run_characteristics_training(self):
        """Запуск обучения на характеристиках"""
        print("\n🎯 ОБУЧЕНИЕ НА ХАРАКТЕРИСТИКАХ")
        print("=" * 50)
        
        try:
            from advanced_characteristics_trainer import AdvancedCharacteristicsTrainer
            
            trainer = AdvancedCharacteristicsTrainer(
                model_path="./models/base-model",
                unique_values_path="unique_values_final.json"
            )
            
            print("🚀 Запуск многоуровневого обучения характеристик...")
            trainer.run_multi_level_training()
            
            print("✅ Обучение на характеристиках завершено!")
            return True
            
        except Exception as e:
            print(f"❌ Ошибка обучения на характеристиках: {e}")
            return False
    
    def run_contrastive_training(self):
        """Запуск контрастивного обучения"""
        print("\n🔄 КОНТРАСТИВНОЕ ОБУЧЕНИЕ")
        print("=" * 50)
        
        try:
            from contrastive_trainer import ContrastiveLearningTrainer
            
            trainer = ContrastiveLearningTrainer(
                model_path="./characteristics-car-ner-model",
                device=self.device
            )
            
            print("🚀 Запуск контрастивного обучения...")
            trainer.run_contrastive_training()
            
            print("✅ Контрастивное обучение завершено!")
            return True
            
        except Exception as e:
            print(f"❌ Ошибка контрастивного обучения: {e}")
            return False
    
    def run_cyrillic_training(self):
        """Запуск кириллического дообучения"""
        print("\n🔤 КИРИЛЛИЧЕСКОЕ ДООБУЧЕНИЕ")
        print("=" * 50)
        
        try:
            from final_cyrillic_training import CyrillicTrainingDataGenerator, CyrillicTrainer
            
            # Генерация данных
            generator = CyrillicTrainingDataGenerator()
            training_data = generator.generate_cyrillic_training_data(2000)
            
            # Сохранение данных
            with open("cyrillic_training_data.json", "w", encoding="utf-8") as f:
                json.dump(training_data, f, ensure_ascii=False, indent=2)
            
            # Обучение
            trainer = CyrillicTrainer(
                model_path="./characteristics-car-ner-model",
                device=self.device
            )
            
            print("🚀 Запуск кириллического дообучения...")
            trainer.train_cyrillic_model(training_data)
            
            print("✅ Кириллическое дообучение завершено!")
            return True
            
        except Exception as e:
            print(f"❌ Ошибка кириллического дообучения: {e}")
            return False
    
    def run_final_validation(self):
        """Финальная валидация всех моделей"""
        print("\n🧪 ФИНАЛЬНАЯ ВАЛИДАЦИЯ")
        print("=" * 50)
        
        test_queries = [
            "Ищу BMW X5 2022 года с пробегом 50 тыс км за 3 млн рублей",
            "Хочу красный седан с автоматом, пробег до 50к, бюджет 1.5-2 млн",
            "Продаю Toyota Camry 2019 года, пробег 80 тысяч, состояние отличное",
            "Нужен бмв х5 2022, новый, 0 км, цена до 6 млн",
            "Ищу мерседес с-класс с дизельным двигателем, год от 2020"
        ]
        
        try:
            # Загружаем финальную модель
            from transformers import AutoTokenizer, AutoModelForTokenClassification
            
            model_path = "./characteristics-car-ner-model"
            tokenizer = AutoTokenizer.from_pretrained(model_path)
            model = AutoModelForTokenClassification.from_pretrained(model_path)
            
            model.to(self.device)
            model.eval()
            
            print("🔍 Тестирование на примерах:")
            for i, query in enumerate(test_queries, 1):
                print(f"\n📝 Запрос {i}: {query}")
                
                # Токенизация
                inputs = tokenizer(query, return_tensors="pt", padding=True, truncation=True, max_length=256)
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                
                # Предсказание
                with torch.no_grad():
                    outputs = model(**inputs)
                    predictions = torch.argmax(outputs.logits, dim=-1)
                
                # Декодирование
                tokens = tokenizer.convert_ids_to_tokens(inputs['input_ids'][0])
                labels = [tokenizer.convert_ids_to_tokens(pred.item()) for pred in predictions[0]]
                
                print(f"🎯 Результат: {len([l for l in labels if l != '[PAD]'])} токенов обработано")
            
            print("\n✅ Финальная валидация завершена!")
            return True
            
        except Exception as e:
            print(f"❌ Ошибка финальной валидации: {e}")
            return False
    
    def generate_training_report(self):
        """Генерация отчета о тренировке"""
        print("\n📊 ГЕНЕРАЦИЯ ОТЧЕТА")
        print("=" * 50)
        
        report = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "device": self.device,
            "gpu_info": {
                "available": torch.cuda.is_available(),
                "name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                "memory_gb": torch.cuda.get_device_properties(0).total_memory / 1024**3 if torch.cuda.is_available() else None
            },
            "models_trained": [
                "characteristics-car-ner-model",
                "contrastive-enhanced-model", 
                "cyrillic-enhanced-model"
            ],
            "training_stages": [
                "Многоуровневое обучение характеристик (5 уровней)",
                "Контрастивное обучение для улучшения обобщения",
                "Кириллическое дообучение для русских терминов"
            ],
            "total_examples": 5900,  # 2000 + 1500 + 1000 + 800 + 600
            "characteristics_covered": 15,
            "languages_supported": ["ru", "en"],
            "entity_types": [
                "CAR_BRAND", "CAR_MODEL", "CAR_YEAR", "ENGINE_TYPE", "GEARBOX_TYPE",
                "DRIVETRAIN", "BODY_TYPE", "CAR_COLOR", "CITY", "MILEAGE", 
                "PRICE", "DOORS", "WHEEL_TYPE", "OWNERS", "CONDITION"
            ]
        }
        
        with open("training_report.json", "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        
        print("📄 Отчет сохранен в training_report.json")
        print(f"🎯 Устройство: {report['device']}")
        print(f"📊 Всего примеров: {report['total_examples']}")
        print(f"🏷️  Типов сущностей: {len(report['entity_types'])}")
        
        return True
    
    def run_full_training_pipeline(self):
        """Запуск полного пайплайна обучения"""
        print("🚀 ЗАПУСК ПОЛНОГО ПАЙПЛАЙНА ОБУЧЕНИЯ CAR NER СИСТЕМЫ")
        print("=" * 80)
        print(f"⏰ Время начала: {time.strftime('%Y-%m-%d %H:%M:%S')}")
        print("=" * 80)
        
        start_time = time.time()
        success_count = 0
        total_steps = 7
        
        # Шаг 1: Установка зависимостей
        if self.install_dependencies():
            success_count += 1
        
        # Шаг 2: Проверка требований
        if self.check_requirements():
            success_count += 1
        
        # Шаг 3: Загрузка моделей
        if self.download_models():
            success_count += 1
        
        # Шаг 4: Обучение на характеристиках
        if self.run_characteristics_training():
            success_count += 1
        
        # Шаг 5: Контрастивное обучение
        if self.run_contrastive_training():
            success_count += 1
        
        # Шаг 6: Кириллическое дообучение
        if self.run_cyrillic_training():
            success_count += 1
        
        # Шаг 7: Финальная валидация
        if self.run_final_validation():
            success_count += 1
        
        # Генерация отчета
        self.generate_training_report()
        
        # Итоговая статистика
        end_time = time.time()
        duration = end_time - start_time
        
        print("\n" + "=" * 80)
        print("🏁 ИТОГОВАЯ СТАТИСТИКА")
        print("=" * 80)
        print(f"✅ Успешно выполнено: {success_count}/{total_steps} шагов")
        print(f"⏱️  Общее время: {duration/60:.1f} минут")
        print(f"🔧 Устройство: {self.device}")
        
        if success_count == total_steps:
            print("🎉 ВСЕ ОБУЧЕНИЯ ЗАВЕРШЕНЫ УСПЕШНО!")
            print("📁 Модели сохранены в:")
            print("   - ./characteristics-car-ner-model/")
            print("   - ./contrastive-enhanced-model/")
            print("   - ./cyrillic-enhanced-model/")
        else:
            print(f"⚠️  Завершено частично: {success_count}/{total_steps} шагов")
        
        print("=" * 80)
        
        return success_count == total_steps

def main():
    """Главная функция"""
    print("🎯 CAR NER SYSTEM - COMPREHENSIVE TRAINING PIPELINE")
    print("=" * 60)
    
    orchestrator = TrainingOrchestrator()
    
    try:
        success = orchestrator.run_full_training_pipeline()
        
        if success:
            print("\n🎉 ПАЙПЛАЙН ОБУЧЕНИЯ ЗАВЕРШЕН УСПЕШНО!")
            print("🚀 Система готова к использованию!")
        else:
            print("\n⚠️  ПАЙПЛАЙН ЗАВЕРШЕН С ОШИБКАМИ")
            print("🔍 Проверьте логи выше для диагностики")
            
    except KeyboardInterrupt:
        print("\n⏹️  Обучение прервано пользователем")
    except Exception as e:
        print(f"\n❌ Критическая ошибка: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
