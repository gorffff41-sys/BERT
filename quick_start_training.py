#!/usr/bin/env python3
"""
Быстрый запуск обучения с проверкой GPU и оптимизацией
"""

import os
import sys
import torch
import subprocess
from pathlib import Path

def check_gpu():
    """Проверка и настройка GPU"""
    print("🔍 ПРОВЕРКА GPU")
    print("=" * 40)
    
    if torch.cuda.is_available():
        gpu_count = torch.cuda.device_count()
        gpu_name = torch.cuda.get_device_name(0)
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
        
        print(f"✅ GPU обнаружен: {gpu_name}")
        print(f"📊 Количество GPU: {gpu_count}")
        print(f"💾 Память GPU: {gpu_memory:.1f} GB")
        
        # Настройка переменных окружения для оптимизации GPU
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"
        os.environ["TORCH_CUDA_ARCH_LIST"] = "6.0;6.1;7.0;7.5;8.0;8.6"
        
        return True
    else:
        print("⚠️  GPU не обнаружен, используется CPU")
        return False

def install_requirements():
    """Установка требований"""
    print("\n📦 УСТАНОВКА ТРЕБОВАНИЙ")
    print("=" * 40)
    
    requirements = [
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
    
    for req in requirements:
        try:
            print(f"📥 Установка {req}...")
            subprocess.run([sys.executable, "-m", "pip", "install", req, "--quiet"], 
                         check=True, capture_output=True)
            print(f"✅ {req}")
        except subprocess.CalledProcessError:
            print(f"❌ Ошибка: {req}")

def run_training():
    """Запуск обучения"""
    print("\n🚀 ЗАПУСК ОБУЧЕНИЯ")
    print("=" * 40)
    
    # Проверяем наличие файлов
    required_files = [
        "advanced_characteristics_trainer.py",
        "contrastive_trainer.py",
        "final_cyrillic_training.py",
        "unique_values_final.json"
    ]
    
    missing = [f for f in required_files if not Path(f).exists()]
    if missing:
        print(f"❌ Отсутствуют файлы: {missing}")
        return False
    
    # Запускаем основной скрипт
    try:
        subprocess.run([sys.executable, "run_all_training.py"], check=True)
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Ошибка запуска: {e}")
        return False

def main():
    """Главная функция"""
    print("🎯 QUICK START - CAR NER TRAINING")
    print("=" * 50)
    
    # Проверка GPU
    gpu_available = check_gpu()
    
    # Установка требований
    install_requirements()
    
    # Запуск обучения
    success = run_training()
    
    if success:
        print("\n🎉 ОБУЧЕНИЕ ЗАВЕРШЕНО УСПЕШНО!")
    else:
        print("\n❌ ОБУЧЕНИЕ ЗАВЕРШЕНО С ОШИБКАМИ")

if __name__ == "__main__":
    main()
