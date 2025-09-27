# 🚀 Загрузка Car NER System на GitHub

## 📋 Инструкции по загрузке

### Автоматическая загрузка

#### 1. Запуск автоматического скрипта
```bash
python setup_github.py
```

Скрипт автоматически:
- ✅ Проверит установку Git
- ✅ Инициализирует Git репозиторий
- ✅ Добавит все файлы
- ✅ Создаст начальный коммит
- ✅ Настроит remote origin
- ✅ Загрузит на GitHub

### Ручная загрузка

#### 1. Инициализация Git репозитория
```bash
# Инициализация
git init

# Создание main ветки
git checkout -b main
```

#### 2. Настройка конфигурации Git
```bash
# Настройка имени пользователя
git config --global user.name "Ваше имя"

# Настройка email
git config --global user.email "ваш@email.com"
```

#### 3. Добавление файлов
```bash
# Добавление всех файлов
git add .

# Проверка статуса
git status
```

#### 4. Создание коммита
```bash
# Создание начального коммита
git commit -m "Initial commit: Car NER System

- Комплексная система извлечения автомобильных сущностей
- Поддержка 15+ типов сущностей
- ML + Rule-based подход
- F1-score до 98.86%
- Готовность к продакшену"
```

#### 5. Настройка remote репозитория
```bash
# Добавление remote origin
git remote add origin https://github.com/gorffff41-sys/BERT.git

# Проверка remote
git remote -v
```

#### 6. Загрузка на GitHub
```bash
# Загрузка на GitHub
git push -u origin main
```

## 🔧 Настройка аутентификации

### Personal Access Token (рекомендуется)

#### 1. Создание токена
1. Перейдите в GitHub → Settings → Developer settings → Personal access tokens
2. Нажмите "Generate new token"
3. Выберите scopes: `repo`, `workflow`
4. Скопируйте токен

#### 2. Использование токена
```bash
# При запросе пароля используйте токен вместо пароля
git push -u origin main
# Username: ваш_username
# Password: ваш_token
```

### SSH ключи

#### 1. Генерация SSH ключа
```bash
# Генерация ключа
ssh-keygen -t ed25519 -C "ваш@email.com"

# Добавление в ssh-agent
ssh-add ~/.ssh/id_ed25519
```

#### 2. Добавление ключа в GitHub
1. Скопируйте публичный ключ: `cat ~/.ssh/id_ed25519.pub`
2. GitHub → Settings → SSH and GPG keys → New SSH key
3. Вставьте ключ

#### 3. Изменение remote URL на SSH
```bash
# Изменение на SSH
git remote set-url origin git@github.com:gorffff41-sys/BERT.git

# Проверка
git remote -v
```

## 📁 Структура загружаемых файлов

```
BERT/
├── 📄 README.md                       # Основная документация
├── 📄 LICENSE                         # MIT лицензия
├── 📄 .gitignore                      # Игнорируемые файлы
├── 📄 requirements_training.txt       # Зависимости
├── 📄 setup_github.py                 # Скрипт настройки GitHub
├── 📄 GITHUB_SETUP.md                 # Инструкции по загрузке
├── 📁 training/                       # Скрипты обучения
│   ├── train_car_ner.py              # Основной скрипт обучения
│   ├── final_cyrillic_training.py    # Кириллическое обучение
│   ├── advanced_characteristics_trainer.py # Обучение характеристик
│   ├── contrastive_trainer.py        # Контрастивное обучение
│   ├── robust_dataset_generator.py   # Генератор данных
│   └── improved_tokenizer.py         # Улучшенный токенизатор
├── 📁 testing/                        # Тестирование
│   ├── test_car_ner_models.py        # Комплексное тестирование
│   ├── quick_test_model.py           # Быстрое тестирование
│   ├── check_system.py               # Проверка системы
│   └── README_TESTING.md             # Документация тестирования
├── 📁 production/                     # Продакшен код
│   ├── production_car_ner_system.py  # Основная система
│   └── enhanced_car_ner_system.py    # Расширенная система
└── 📁 data/                          # Данные (если есть)
    └── unique_values_final.json      # Словари сущностей
```

## 🚨 Важные замечания

### Файлы, которые НЕ загружаются (.gitignore)
- `models/` - обученные модели (слишком большие)
- `data/` - большие датасеты
- `__pycache__/` - кэш Python
- `.env` - переменные окружения
- `*.log` - логи
- `venv/` - виртуальные окружения

### Рекомендации по размеру файлов
- **Максимальный размер файла**: 100MB
- **Рекомендуемый размер репозитория**: < 1GB
- **Большие файлы**: используйте Git LFS

## 🔍 Проверка загрузки

### После загрузки проверьте:
1. **Репозиторий доступен**: https://github.com/gorffff41-sys/BERT
2. **README отображается**: корректное форматирование
3. **Все файлы загружены**: проверьте структуру
4. **Лицензия указана**: MIT лицензия
5. **Topics добавлены**: `ner`, `nlp`, `bert`, `automotive`, `russian`

### Добавление Topics
1. Перейдите в репозиторий
2. Нажмите ⚙️ → Manage topics
3. Добавьте: `ner`, `nlp`, `bert`, `automotive`, `russian`, `machine-learning`

## 📊 Статистика репозитория

После загрузки репозиторий будет содержать:
- **~20 Python файлов**
- **~5000+ строк кода**
- **Полная документация**
- **Готовность к использованию**

## 🎯 Следующие шаги

### После загрузки:
1. **Создайте Release**: версия 1.0.0
2. **Добавьте Issues**: для обратной связи
3. **Настройте Actions**: для CI/CD
4. **Создайте Wiki**: дополнительная документация
5. **Добавьте Contributors**: если есть

### Создание Release
```bash
# Создание тега
git tag -a v1.0.0 -m "Release version 1.0.0"

# Загрузка тега
git push origin v1.0.0
```

## 🆘 Устранение проблем

### Ошибка аутентификации
```bash
# Очистка кэша
git config --global --unset credential.helper
git config --global credential.helper store

# Повторная попытка
git push -u origin main
```

### Ошибка размера файла
```bash
# Установка Git LFS
git lfs install

# Отслеживание больших файлов
git lfs track "*.bin"
git lfs track "*.pth"
git lfs track "*.model"

# Добавление .gitattributes
git add .gitattributes
git commit -m "Add Git LFS tracking"
```

### Ошибка ветки
```bash
# Переименование ветки
git branch -m master main
git push -u origin main
```

## 🎉 Готово!

После успешной загрузки ваш репозиторий будет доступен по адресу:
**https://github.com/gorffff41-sys/BERT**

**Удачной загрузки! 🚀**
