#!/usr/bin/env python3
"""
Проверка готовности системы к обучению
"""

import os
import sys
import torch
import subprocess
from pathlib import Path

def check_python_version():
    """Проверка версии Python"""
    print("🐍 ПРОВЕРКА PYTHON")
    print("=" * 30)
    
    version = sys.version_info
    print(f"Версия Python: {version.major}.{version.minor}.{version.micro}")
    
    if version.major >= 3 and version.minor >= 8:
        print("✅ Python версия подходит")
        return True
    else:
        print("❌ Требуется Python 3.8+")
        return False

def check_gpu():
    """Проверка GPU"""
    print("\n🚀 ПРОВЕРКА GPU")
    print("=" * 30)
    
    if torch.cuda.is_available():
        gpu_count = torch.cuda.device_count()
        gpu_name = torch.cuda.get_device_name(0)
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
        
        print(f"✅ GPU: {gpu_name}")
        print(f"📊 Количество: {gpu_count}")
        print(f"💾 Память: {gpu_memory:.1f} GB")
        return True
    else:
        print("⚠️  GPU не обнаружен")
        return False

def check_dependencies():
    """Проверка зависимостей"""
    print("\n📦 ПРОВЕРКА ЗАВИСИМОСТЕЙ")
    print("=" * 30)
    
    required_packages = [
        'torch', 'transformers', 'tokenizers', 'accelerate',
        'numpy', 'scikit-learn', 'tqdm', 'seqeval',
        'pymorphy2', 'transliterate'
    ]
    
    missing = []
    for package in required_packages:
        try:
            __import__(package)
            print(f"✅ {package}")
        except ImportError:
            print(f"❌ {package}")
            missing.append(package)
    
    if missing:
        print(f"\n❌ Отсутствуют: {missing}")
        return False
    else:
        print("\n✅ Все зависимости установлены")
        return True

def check_files():
    """Проверка необходимых файлов"""
    print("\n📁 ПРОВЕРКА ФАЙЛОВ")
    print("=" * 30)
    
    required_files = [
        "advanced_characteristics_trainer.py",
        "contrastive_trainer.py",
        "final_cyrillic_training.py",
        "unique_values_final.json",
        "run_all_training.py"
    ]
    
    missing = []
    for file in required_files:
        if Path(file).exists():
            print(f"✅ {file}")
        else:
            print(f"❌ {file}")
            missing.append(file)
    
    if missing:
        print(f"\n❌ Отсутствуют: {missing}")
        return False
    else:
        print("\n✅ Все файлы найдены")
        return True

def check_memory():
    """Проверка памяти"""
    print("\n💾 ПРОВЕРКА ПАМЯТИ")
    print("=" * 30)
    
    try:
        import psutil
        memory = psutil.virtual_memory()
        total_gb = memory.total / 1024**3
        available_gb = memory.available / 1024**3
        
        print(f"📊 Общая память: {total_gb:.1f} GB")
        print(f"📊 Доступно: {available_gb:.1f} GB")
        
        if total_gb >= 8:
            print("✅ Память достаточна")
            return True
        else:
            print("⚠️  Рекомендуется 8GB+ RAM")
            return False
    except ImportError:
        print("⚠️  psutil не установлен, проверка пропущена")
        return True

def main():
    """Главная функция проверки"""
    print("🔍 ПРОВЕРКА ГОТОВНОСТИ СИСТЕМЫ К ОБУЧЕНИЮ")
    print("=" * 50)
    
    checks = [
        check_python_version(),
        check_gpu(),
        check_dependencies(),
        check_files(),
        check_memory()
    ]
    
    passed = sum(checks)
    total = len(checks)
    
    print("\n" + "=" * 50)
    print("📊 ИТОГОВАЯ ОЦЕНКА")
    print("=" * 50)
    print(f"✅ Пройдено: {passed}/{total} проверок")
    
    if passed == total:
        print("🎉 СИСТЕМА ГОТОВА К ОБУЧЕНИЮ!")
        print("\n🚀 Запустите обучение:")
        print("   python run_all_training.py")
    else:
        print("⚠️  СИСТЕМА НЕ ГОТОВА")
        print("\n🔧 Исправьте ошибки выше и повторите проверку")
    
    print("=" * 50)

if __name__ == "__main__":
    main()
