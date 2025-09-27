#!/usr/bin/env python3
"""
Быстрое тестирование одной модели Car NER системы
"""

import os
import sys
import torch
import time
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

# Отключаем TensorFlow
os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["USE_TF"] = "0"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

def quick_test_model(model_path: str = "./final-car-ner-model"):
    """Быстрое тестирование модели"""
    print("🧪 БЫСТРОЕ ТЕСТИРОВАНИЕ МОДЕЛИ CAR NER")
    print("=" * 50)
    
    # Настройка устройства
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"🔧 Устройство: {device}")
    
    # Загрузка модели
    try:
        from transformers import AutoTokenizer, AutoModelForTokenClassification
        
        print(f"📥 Загрузка модели из {model_path}...")
        
        if not Path(model_path).exists():
            print(f"❌ Модель не найдена в {model_path}")
            return False
        
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = AutoModelForTokenClassification.from_pretrained(model_path)
        
        model.to(device)
        model.eval()
        
        print("✅ Модель загружена успешно")
        
    except Exception as e:
        print(f"❌ Ошибка загрузки модели: {e}")
        return False
    
    # Тестовые запросы
    test_queries = [
        "Ищу BMW X5 2022 года с пробегом 50 тыс км за 3 млн рублей",
        "Хочу красный седан с автоматом, пробег до 50к, бюджет 1.5-2 млн",
        "Продаю Toyota Camry 2019 года, пробег 80 тысяч, состояние отличное",
        "Нужен бмв х5 2022, новый, 0 км, цена до 6 млн",
        "Ищу мерседес с-класс с дизельным двигателем, год от 2020",
        "Хочу белый седан с бензиновым двигателем и механической КПП",
        "Нужен кроссовер с гибридным двигателем в Москве",
        "Продаю черный внедорожник с 4 дверями и правым рулем",
        "Бюджет до 2 млн рублей, пробег не более 100 тысяч км",
        "Ищу серебристый BMW X6 2023 года с пробегом 30к, автомат, полный привод"
    ]
    
    # Маппинг ID к типам сущностей
    id_to_label = {
        0: "O", 1: "CAR_BRAND", 2: "CAR_MODEL", 3: "CAR_YEAR",
        4: "ENGINE_TYPE", 5: "GEARBOX_TYPE", 6: "DRIVETRAIN",
        7: "BODY_TYPE", 8: "CAR_COLOR", 9: "CITY",
        10: "PRICE", 11: "MILEAGE", 12: "DOORS",
        13: "WHEEL_TYPE", 14: "OWNERS", 15: "CONDITION"
    }
    
    def predict_entities(text):
        """Предсказание сущностей"""
        try:
            # Токенизация
            inputs = tokenizer(
                text, 
                return_tensors="pt", 
                padding=True, 
                truncation=True, 
                max_length=256
            )
            inputs = {k: v.to(device) for k, v in inputs.items()}
            
            # Предсказание
            with torch.no_grad():
                outputs = model(**inputs)
                predictions = torch.argmax(outputs.logits, dim=-1)
            
            # Декодирование токенов
            tokens = tokenizer.convert_ids_to_tokens(inputs['input_ids'][0])
            labels = predictions[0].cpu().numpy()
            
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
    
    # Тестирование
    print(f"\n🧪 ТЕСТИРОВАНИЕ НА {len(test_queries)} ЗАПРОСАХ")
    print("=" * 50)
    
    total_time = 0
    total_entities = 0
    
    for i, query in enumerate(test_queries, 1):
        print(f"\n📝 Запрос {i}: {query}")
        
        start_time = time.time()
        entities = predict_entities(query)
        prediction_time = time.time() - start_time
        
        total_time += prediction_time
        entity_count = sum(len(v) for v in entities.values())
        total_entities += entity_count
        
        print(f"🎯 Найдено сущностей: {entity_count}")
        for entity_type, values in entities.items():
            print(f"   {entity_type}: {values}")
        print(f"⏱️  Время: {prediction_time:.3f}s")
    
    # Итоговая статистика
    print(f"\n📊 ИТОГОВАЯ СТАТИСТИКА")
    print("=" * 50)
    print(f"📝 Протестировано запросов: {len(test_queries)}")
    print(f"🎯 Всего найдено сущностей: {total_entities}")
    print(f"⏱️  Общее время: {total_time:.3f}s")
    print(f"⚡ Среднее время на запрос: {total_time/len(test_queries):.3f}s")
    print(f"🎯 Среднее сущностей на запрос: {total_entities/len(test_queries):.1f}")
    
    return True

def main():
    """Главная функция"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Быстрое тестирование модели Car NER")
    parser.add_argument("--model", default="./final-car-ner-model", 
                       help="Путь к модели (по умолчанию: ./final-car-ner-model)")
    
    args = parser.parse_args()
    
    try:
        success = quick_test_model(args.model)
        
        if success:
            print("\n🎉 ТЕСТИРОВАНИЕ ЗАВЕРШЕНО УСПЕШНО!")
        else:
            print("\n❌ ТЕСТИРОВАНИЕ ЗАВЕРШЕНО С ОШИБКАМИ")
            
    except KeyboardInterrupt:
        print("\n⏹️  Тестирование прервано пользователем")
    except Exception as e:
        print(f"\n❌ Критическая ошибка: {e}")

if __name__ == "__main__":
    main()
