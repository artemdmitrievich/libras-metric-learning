# Развёртывание Libras Metric Learning на Windows

Инструкция для разработки с нуля на 64-битной Windows: от клонирования репозитория до обучения модели на C и сборки приложения `Libras.exe`.

## 1. Установка инструментов

Установить:

- [Git for Windows](https://git-scm.com/download/win);
- [Python 3.12 x64](https://www.python.org/downloads/windows/) (при установке включить Python Launcher и, если доступно, Add Python to PATH);
- [MSYS2](https://www.msys2.org/), желательно в `C:\msys64`.

Открыть терминал **MSYS2 UCRT64** (не MSYS и не MINGW32).

Обновить пакеты:

```bash
pacman -Syu
```

Если MSYS2 предложит закрыть терминал после обновления, открыть UCRT64 заново и повторить команду. Затем установить компилятор и Make:

```bash
pacman -S --needed mingw-w64-ucrt-x86_64-gcc mingw-w64-ucrt-x86_64-make
```

Добавить в пользовательскую переменную `Path` каталог `C:\msys64\ucrt64\bin`:

1. Открыть «Изменение переменных среды для текущего пользователя» через поиск Windows.
2. В пользовательских переменных выбрать `Path` → «Изменить» → «Создать».
3. Добавить `C:\msys64\ucrt64\bin` (если есть другой MinGW, разместить новый путь выше него).
4. Закрыть и заново открыть PowerShell; если используется VS Code, перезапустить и его.

Далее все команды выполнять в **PowerShell** из корня репозитория (после клонирования).

Проверить инструменты:

```powershell
git --version
where.exe gcc
gcc --version
gcc -dumpmachine
mingw32-make --version
py -3.12 -c "import sys, struct; print(sys.version); print(struct.calcsize('P') * 8)"
```

Ожидаемая архитектура GCC: `x86_64-w64-mingw32`. Python должен вывести версию 3.12 и `64`. Иначе DLL и Python могут оказаться несовместимыми.

## 2. Клонирование репозитория

Выбрать удобную папку, например `C:\dev` (предпочтительно путь без кириллицы), открыть в ней PowerShell:

```powershell
git clone https://github.com/artemdmitrievich/libras-metric-learning.git
cd libras-metric-learning
```

Для корректного отображения кириллицы в текущем терминале выполнить:

```powershell
.\run.ps1
```

Этот скрипт только настраивает UTF-8. Если PowerShell запрещает запуск скриптов, можно выполнить эквивалентные команды вручную:

```powershell
chcp 65001 > $null
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new()
```

## 3. Виртуальное окружение и зависимости Python

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements_app.txt
```

`requirements_app.txt` подключает `requirements.txt` (NumPy, MediaPipe, OpenCV) и дополнительно устанавливает Pillow и PyInstaller. Устанавливать `requirements.txt` отдельно не нужно. Если графический интерфейс и сборка EXE не нужны, достаточно `python -m pip install -r requirements.txt`.

Проверить, что используется Python виртуального окружения:

```powershell
python -c "import sys; print(sys.executable)"
python -c "import numpy, mediapipe, cv2; print('CV dependencies OK')"
```

Если `Activate.ps1` не запускается из-за политики PowerShell, необязательно менять политику безопасности. Для текущего терминала можно добавить Python из окружения в начало `PATH`:

```powershell
$env:Path = "$(Get-Location)\.venv\Scripts;" + $env:Path
python -m pip install -r requirements_app.txt
```

В каждом новом терминале нужно снова активировать окружение или добавить его в `PATH`: цели Makefile, связанные с Python, вызывают команду `python`.

## 4. Скачивание и подготовка данных

Источник: [Multilingual ISLR MediaPipe Landmarks](https://huggingface.co/datasets/danielelvs/multilingual-islr-mediapipe/tree/main).

В разделе **Files and versions** скачать только `frames.csv` (на момент проверки около 14,1 GB). Остальные файлы датасета и исходные видео для текущей реализации не нужны.

В корне репозитория создать папку:

```powershell
New-Item -ItemType Directory -Force data
```

Поместить скачанный файл в `data/frames.csv`. Убедиться, что файл скачан полностью и не является указателем Git LFS или страницей HTML.

Запустить фильтрацию:

```powershell
mingw32-make run-filter
```

Эта цель запускает `python tools/filter_ufop.py`. Скрипт отбирает строки UFOP, оставляет необходимые координаты рук, носа и плеч и записывает их в `data/ufop.csv`.

```powershell
Get-Item .\data\ufop.csv
```

Для эталонной выборки проекта ожидаются 3040 записей жестов, 56 классов и 5 исполнителей. Каждая строка подготовленного CSV содержит 6 служебных полей и 132 координаты. Фильтр зависит от порядка столбцов в исходном CSV, поэтому при обновлении датасета следует проверить совместимость его схемы (1641 столбец в исходном файле).

Если уже есть подготовленный `ufop.csv`, можно просто скопировать его в `data/` и не скачивать `frames.csv` повторно.

## 5. Компиляция и эксперименты

Для проверки компиляции C-части без обучения:

```powershell
mingw32-make compile-main
```

Будет создан `build/main.exe`. Папку `build/` Makefile создаёт автоматически.

Для запуска эксперимента LOPO (проверка с исключением одного исполнителя):

```powershell
mingw32-make run-main MODE=experiment
```

Режим `experiment` выбран по умолчанию. Он нужен для оценки качества модели, но не обязателен для сборки приложения.

Гиперпараметры модели находятся в `src/config.h`. После изменения гиперпараметров `run-main` заново компилирует C-код. Эксперимент LOPO требует отдельного обучения на каждом из пяти разбиений и может занимать значительное время.

## 6. Обучение и сохранение модели

```powershell
mingw32-make run-main MODE=train
```

В отличие от LOPO, здесь модель обучается на всей выборке. После завершения должен появиться файл `build/model.txt`.

```powershell
Get-Item .\build\model.txt
```

`run-main` автоматически компилирует `main.exe`, запускает его и при успешном завершении удаляет только этот исполняемый файл (`clean-main`). Поэтому отсутствие `main.exe` после обучения является нормальным.

Если есть готовая совместимая модель, можно положить её в `build/model.txt` (при необходимости предварительно создав `build/`) и не запускать обучение повторно.

## 7. Сборка динамической библиотеки

```powershell
mingw32-make compile-lib
```

Результат на Windows — `build/model.dll`. Python вызывает экспортированные функции библиотеки через `ctypes`.

Убедиться, что оба файла существуют:

```powershell
Get-Item .\build\model.dll, .\build\model.txt
```

Проверить загрузку модели:

```powershell
python tools/predict.py
```

Должно появиться сообщение `Модель успешно загружена`.

Дополнительно можно проверить предсказание на первой записи из датасета:

```powershell
python tools/test_predict.py
```

Или передать существующий идентификатор жеста из столбца `sample_id` файла `ufop.csv` первым аргументом. Это проверка связки Python/C, а не независимая оценка качества модели, обученной на всех данных.

## 8. Запуск программ из исходников

Графическое приложение:

```powershell
mingw32-make run-app
```

Эквивалентная команда: `python tools/app.py`.

Распознавание с веб-камеры или из видеофайла:

```powershell
python tools/camera.py
python tools/camera.py --video gesture.mp4
```

Визуализация датасета:

```powershell
mingw32-make run-viewer
```

Для выбора конкретного класса:

```powershell
python tools/view_dataset.py --csv data/ufop.csv --class-id 5
```

Для приложения и камеры необходимы совместимые `build/model.dll` и `build/model.txt`. Визуализатор работает с `data/ufop.csv`.

## 9. Сборка переносимой программы для Windows

В активированном окружении Python 3.12 x64 выполнить:

```powershell
mingw32-make build-app
```

Эквивалентная команда: `python build_app.py`.

Скрипт собирает приложение с помощью PyInstaller и копирует DLL и обученную модель в итоговую папку. Для сборки оба файла в `build/` уже должны существовать.

Итоговая структура:

```text
dist/
└── Libras/
    ├── Libras.exe
    ├── _internal/
    └── build/
        ├── model.dll
        └── model.txt
```

Запуск:

```powershell
.\dist\Libras\Libras.exe
```

Для переноса на другой 64-битный Windows-ПК достаточно скопировать **всю папку `dist/Libras/`**, включая `_internal/` и `build/`. На целевой машине для использования готового приложения не требуется устанавливать Git, GCC, Python или скачивать датасет. Если понадобится runtime DLL компилятора, скрипт сборки пытается скопировать её в `dist/Libras/build/`. Работоспособность сборки следует проверить непосредственно на целевом ПК.

## 10. Продолжение разработки

| Что изменилось | Что выполнить |
| --- | --- |
| Только исходники Python приложения | `mingw32-make run-app` для проверки; `mingw32-make build-app` для нового EXE |
| Реализация предсказания или извлечения признаков на C | `mingw32-make compile-lib`; переобучить модель, если старые веса несовместимы |
| Гиперпараметры обучения (эпохи, шаг обучения) | `mingw32-make run-main MODE=train` |
| Размерность входа, ранг или формат модели | `mingw32-make run-main MODE=train`, затем `mingw32-make compile-lib` |
| Новый эксперимент качества | `mingw32-make run-main MODE=experiment` |
| Новый датасет | Проверить формат данных, запустить фильтрацию и переобучить модель |

После изменения модели или DLL не обязательно заново упаковывать всё приложение: можно скопировать совместимые `model.txt` и/или `model.dll` в `dist/Libras/build/`, предварительно закрыв приложение. При изменении Python-кода потребуется пересобрать EXE.

Важно: цель `compile-main` использует `src/*.c`, а `compile-lib` перечисляет подключаемые исходники явно. Если появится новый C-модуль, от которого зависит библиотека, его нужно добавить в команду цели `compile-lib` в `Makefile`.

## 11. Частые ошибки

- **`gcc` или `mingw32-make` не найден** — проверить `Path` и перезапустить терминал/VS Code.
- **`WinError 193`** — проверить разрядность GCC, DLL и Python; все должны быть x64. После исправления пересобрать DLL.
- **`WinError 126`** — проверить наличие `build/model.dll` и её зависимостей. Их можно посмотреть командой `objdump -p build/model.dll` (строки `DLL Name`).
- **`No such file or directory: data/frames.csv`** — скачать CSV, разместить его по нужному пути, убедиться, что текущая рабочая директория — корень репозитория.
- **`ModuleNotFoundError`** — проверить, активировано ли правильное виртуальное окружение и установлены ли зависимости.
- **Ошибка загрузки модели** — проверить наличие `model.txt`, его совместимость с текущим `config.h` и DLL, при необходимости переобучить модель и пересобрать библиотеку.
- **Кириллица отображается некорректно** — выполнить `run.ps1` либо команды UTF-8 из раздела 2.

## 12. Краткая последовательность после установки инструментов

```powershell
git clone https://github.com/artemdmitrievich/libras-metric-learning.git
cd libras-metric-learning
.\run.ps1
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements_app.txt
New-Item -ItemType Directory -Force data
```

После скачивания `frames.csv` в `data/`:

```powershell
mingw32-make run-filter
mingw32-make run-main MODE=train
mingw32-make compile-lib
python tools/test_predict.py
mingw32-make run-app
mingw32-make build-app
```

LOPO: `mingw32-make run-main MODE=experiment` — отдельный необязательный этап оценки качества.

Инструкция сверена с веткой `main` репозитория (коммит `7928744`) и файлами `Makefile`, `requirements.txt`, `requirements_app.txt`, `run.ps1`, `tools/filter_ufop.py`, `tools/predict.py`, `tools/test_predict.py`, `build_app.py`. Сборка с нуля на чистой Windows в рамках проверки не запускалась.
