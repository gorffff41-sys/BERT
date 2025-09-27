#!/usr/bin/env python3
"""
Оптимизированный запуск обучения с максимальным использованием GPU
"""

import os
import sys
import torch
import subprocess
import time
from pathlib import Path

def optimize_gpu_settings():
    """Оптимизация настроек GPU"""
    print("🚀 ОПТИМИЗАЦИЯ GPU")
    print("=" * 40)
    
    if not torch.cuda.is_available():
        print("⚠️  GPU не обнаружен, используется CPU")
        return False
    
    # Настройка переменных окружения для максимальной производительности
    gpu_settings = {
        "CUDA_VISIBLE_DEVICES": "0",
        "TORCH_CUDA_ARCH_LIST": "6.0;6.1;7.0;7.5;8.0;8.6",
        "PYTORCH_CUDA_ALLOC_CONF": "max_split_size_mb:512",
        "CUDA_LAUNCH_BLOCKING": "0",
        "TORCH_USE_CUDA_DSA": "1"
    }
    
    for key, value in gpu_settings.items():
        os.environ[key] = value
        print(f"✅ {key} = {value}")
    
    # Проверка GPU
    gpu_name = torch.cuda.get_device_name(0)
    gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
    gpu_count = torch.cuda.device_count()
    
    print(f"\n📊 GPU ИНФОРМАЦИЯ:")
    print(f"   Название: {gpu_name}")
    print(f"   Память: {gpu_memory:.1f} GB")
    print(f"   Количество: {gpu_count}")
    
    # Очистка кэша GPU
    torch.cuda.empty_cache()
    print("✅ Кэш GPU очищен")
    
    return True

def install_gpu_optimized_packages():
    """Установка оптимизированных пакетов для GPU"""
    print("\n📦 УСТАНОВКА GPU-ОПТИМИЗИРОВАННЫХ ПАКЕТОВ")
    print("=" * 50)
    
    # Определяем версию CUDA
    cuda_version = torch.version.cuda
    print(f"🔧 CUDA версия: {cuda_version}")
    
    # Установка PyTorch с CUDA
    if cuda_version:
        torch_index = f"https://download.pytorch.org/whl/cu{cuda_version.replace('.', '')}"
        packages = [
            f"torch --index-url {torch_index}",
            f"torchvision --index-url {torch_index}",
            f"torchaudio --index-url {torch_index}",
            "transformers>=4.45.2",
            "accelerate>=1.1.1",
            "tokenizers>=0.20.3"
        ]
    else:
        packages = [
            "torch>=2.0.0",
            "transformers>=4.45.2",
            "accelerate>=1.1.1",
            "tokenizers>=0.20.3"
        ]
    
    for package in packages:
        try:
            print(f"📥 Установка {package}...")
            subprocess.run([sys.executable, "-m", "pip", "install", package, "--upgrade"], 
                         check=True, capture_output=True, text=True)
            print(f"✅ {package.split()[0]}")
        except subprocess.CalledProcessError as e:
            print(f"❌ Ошибка: {package.split()[0]}")

def run_training_with_monitoring():
    """Запуск обучения с мониторингом GPU"""
    print("\n🎯 ЗАПУСК ОБУЧЕНИЯ С МОНИТОРИНГОМ")
    print("=" * 50)
    
    # Создаем скрипт мониторинга GPU
    monitor_script = """
import time
import torch
import psutil
import os

def monitor_resources():
    while True:
        if torch.cuda.is_available():
            gpu_memory = torch.cuda.memory_allocated(0) / 1024**3
            gpu_max = torch.cuda.max_memory_allocated(0) / 1024**3
            gpu_util = torch.cuda.utilization(0) if hasattr(torch.cuda, 'utilization') else 0
            
            print(f"GPU: {gpu_memory:.1f}GB/{gpu_max:.1f}GB, Util: {gpu_util}%")
        
        cpu_percent = psutil.cpu_percent()
        memory = psutil.virtual_memory()
        print(f"CPU: {cpu_percent}%, RAM: {memory.percent}%")
        
        time.sleep(10)

if __name__ == "__main__":
    monitor_resources()
"""
    
    with open("gpu_monitor.py", "w") as f:
        f.write(monitor_script)
    
    # Запускаем мониторинг в фоне
    monitor_process = subprocess.Popen([sys.executable, "gpu_monitor.py"])
    
    try:
        # Запускаем основное обучение
        print("🚀 Запуск основного обучения...")
        result = subprocess.run([sys.executable, "run_all_training.py"], 
                              capture_output=False, text=True)
        
        return result.returncode == 0
        
    finally:
        # Останавливаем мониторинг
        monitor_process.terminate()
        monitor_process.wait()
        
        # Удаляем временный файл
        if Path("gpu_monitor.py").exists():
            Path("gpu_monitor.py").unlink()

def main():
    """Главная функция"""
    print("🎯 GPU-ОПТИМИЗИРОВАННОЕ ОБУЧЕНИЕ CAR NER СИСТЕМЫ")
    print("=" * 60)
    print(f"⏰ Время начала: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)
    
    start_time = time.time()
    
    # Оптимизация GPU
    gpu_available = optimize_gpu_settings()
    
    # Установка пакетов
    install_gpu_optimized_packages()
    
    # Проверка готовности
    print("\n🔍 ПРОВЕРКА ГОТОВНОСТИ")
    print("=" * 40)
    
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
    
    print("✅ Все файлы найдены")
    
    # Запуск обучения
    success = run_training_with_monitoring()
    
    # Итоговая статистика
    end_time = time.time()
    duration = end_time - start_time
    
    print("\n" + "=" * 60)
    print("🏁 ИТОГОВАЯ СТАТИСТИКА")
    print("=" * 60)
    print(f"⏱️  Общее время: {duration/60:.1f} минут")
    print(f"🚀 GPU использовался: {'Да' if gpu_available else 'Нет'}")
    
    if success:
        print("🎉 ОБУЧЕНИЕ ЗАВЕРШЕНО УСПЕШНО!")
        print("📁 Модели сохранены в:")
        print("   - ./characteristics-car-ner-model/")
        print("   - ./contrastive-enhanced-model/")
        print("   - ./cyrillic-enhanced-model/")
    else:
        print("❌ ОБУЧЕНИЕ ЗАВЕРШЕНО С ОШИБКАМИ")
    
    print("=" * 60)
    
    return success

if __name__ == "__main__":
    try:
        success = main()
        sys.exit(0 if success else 1)
    except KeyboardInterrupt:
        print("\n⏹️  Обучение прервано пользователем")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Критическая ошибка: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
