#!/usr/bin/env python3
"""
Скрипт для настройки Git репозитория и загрузки на GitHub
"""

import os
import subprocess
import sys
from pathlib import Path

def run_command(command, description):
    """Выполнение команды с выводом результата"""
    print(f"🔄 {description}...")
    try:
        result = subprocess.run(command, shell=True, capture_output=True, text=True)
        if result.returncode == 0:
            print(f"✅ {description} - успешно")
            if result.stdout.strip():
                print(f"   {result.stdout.strip()}")
        else:
            print(f"❌ {description} - ошибка")
            if result.stderr.strip():
                print(f"   {result.stderr.strip()}")
            return False
        return True
    except Exception as e:
        print(f"❌ {description} - исключение: {e}")
        return False

def check_git_installed():
    """Проверка установки Git"""
    return run_command("git --version", "Проверка установки Git")

def init_git_repo():
    """Инициализация Git репозитория"""
    if Path(".git").exists():
        print("ℹ️  Git репозиторий уже инициализирован")
        return True
    
    return run_command("git init", "Инициализация Git репозитория")

def add_files():
    """Добавление файлов в Git"""
    # Добавляем все файлы кроме тех, что в .gitignore
    return run_command("git add .", "Добавление файлов в Git")

def create_initial_commit():
    """Создание начального коммита"""
    return run_command('git commit -m "Initial commit: Car NER System"', "Создание начального коммита")

def setup_remote():
    """Настройка удаленного репозитория"""
    remote_url = "https://github.com/gorffff41-sys/BERT.git"
    
    # Проверяем существование remote
    result = subprocess.run("git remote -v", shell=True, capture_output=True, text=True)
    if "origin" in result.stdout:
        print("ℹ️  Remote origin уже настроен")
        return True
    
    return run_command(f"git remote add origin {remote_url}", "Настройка remote origin")

def push_to_github():
    """Загрузка на GitHub"""
    return run_command("git push -u origin main", "Загрузка на GitHub")

def create_main_branch():
    """Создание и переключение на main ветку"""
    # Проверяем текущую ветку
    result = subprocess.run("git branch --show-current", shell=True, capture_output=True, text=True)
    current_branch = result.stdout.strip()
    
    if current_branch == "main":
        print("ℹ️  Уже на ветке main")
        return True
    
    # Создаем и переключаемся на main
    if run_command("git checkout -b main", "Создание ветки main"):
        return True
    
    # Если не удалось создать, пробуем переключиться
    return run_command("git checkout main", "Переключение на ветку main")

def setup_git_config():
    """Настройка конфигурации Git"""
    print("🔧 Настройка конфигурации Git...")
    
    # Проверяем существование конфигурации
    result = subprocess.run("git config user.name", shell=True, capture_output=True, text=True)
    if not result.stdout.strip():
        print("⚠️  Не настроено имя пользователя Git")
        print("   Выполните: git config --global user.name 'Ваше имя'")
    
    result = subprocess.run("git config user.email", shell=True, capture_output=True, text=True)
    if not result.stdout.strip():
        print("⚠️  Не настроен email пользователя Git")
        print("   Выполните: git config --global user.email 'ваш@email.com'")
    
    return True

def main():
    """Главная функция"""
    print("🚀 НАСТРОЙКА GIT РЕПОЗИТОРИЯ ДЛЯ CAR NER SYSTEM")
    print("=" * 60)
    
    # Проверка Git
    if not check_git_installed():
        print("❌ Git не установлен. Установите Git и повторите попытку.")
        return False
    
    # Настройка конфигурации
    setup_git_config()
    
    # Инициализация репозитория
    if not init_git_repo():
        return False
    
    # Создание main ветки
    if not create_main_branch():
        return False
    
    # Добавление файлов
    if not add_files():
        return False
    
    # Создание коммита
    if not create_initial_commit():
        return False
    
    # Настройка remote
    if not setup_remote():
        return False
    
    # Загрузка на GitHub
    if not push_to_github():
        print("⚠️  Не удалось загрузить на GitHub")
        print("   Возможные причины:")
        print("   1. Нет доступа к репозиторию")
        print("   2. Не настроена аутентификация")
        print("   3. Репозиторий не существует")
        print("")
        print("   Ручная загрузка:")
        print("   1. Создайте репозиторий на GitHub")
        print("   2. Выполните: git push -u origin main")
        return False
    
    print("\n🎉 РЕПОЗИТОРИЙ УСПЕШНО НАСТРОЕН И ЗАГРУЖЕН НА GITHUB!")
    print("🔗 Ссылка: https://github.com/gorffff41-sys/BERT")
    
    return True

if __name__ == "__main__":
    try:
        success = main()
        
        if success:
            print("\n✅ Все готово! Репозиторий доступен на GitHub.")
        else:
            print("\n❌ Настройка завершена с ошибками.")
            print("   Проверьте сообщения выше и исправьте проблемы.")
            
    except KeyboardInterrupt:
        print("\n⏹️  Настройка прервана пользователем")
    except Exception as e:
        print(f"\n❌ Критическая ошибка: {e}")
        import traceback
        traceback.print_exc()
