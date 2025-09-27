# 🚀 Быстрый старт Car NER System

## ⚡ За 5 минут

### 1. Клонирование и установка
```bash
git clone https://github.com/gorffff41-sys/BERT.git
cd BERT
pip install -r requirements_training.txt
```

### 2. Тестирование системы
```bash
python quick_test_model.py
```

### 3. Использование
```python
from production_car_ner_system import ProductionCarNERSystem

ner_system = ProductionCarNERSystem()
result = ner_system.process("Ищу BMW X5 2022 года")
print(result)
```

## 🎯 Готово!

Система извлекает 15+ типов автомобильных сущностей с точностью 98.86%!

**Подробная документация**: [README.md](README.md)
