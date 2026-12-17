# rag-project-shumeiko — довідник з правил спорту на основі RAG

Навчальний проєкт з дисципліни «Технології розроблення програмного забезпечення гібридних систем штучного інтелекту» (ХНУРЕ, гр. ІПЗм-26-2, Шумейко А. О.).

## Сценарій

Система відповідає англійською мовою на запитання про правила спортивних ігор, наприклад «Can a goalkeeper pick up the ball after a teammate heads it back to him?». Користувач — гравець-аматор, тренер або суддя аматорських змагань. Відповідь спирається на обговорення правил з Sports Stack Exchange і містить посилання на знайдені уривки; на запитання поза межами правил система відповідає відмовою.

## Встановлення стеку

Стек: Python, векторне сховище Chroma, модель ембедингів BAAI/bge-small-en-v1.5 (sentence-transformers), модель генерації Qwen 2.5 7B через Ollama.

1. Встановити Python 3.10 або новіший.
2. Створити віртуальне середовище та встановити бібліотеки:

   ```powershell
   python -m venv .venv
   .venv\Scripts\python.exe -m pip install sentence-transformers chromadb ollama beautifulsoup4 rank-bm25
   ```

3. Встановити [Ollama](https://ollama.com/download) та завантажити модель генерації:

   ```powershell
   ollama pull qwen2.5:7b
   ```

Модель ембедингів завантажується бібліотекою sentence-transformers автоматично під час першого запуску.

## Запуск

Відповідь на запитання з цитуванням джерел (гібридний пошук і Qwen 2.5 7B через Ollama):

```powershell
.venv\Scripts\python.exe src\rag.py "Can a goalkeeper pick up the ball after a teammate heads it back to him?"
.venv\Scripts\python.exe src\rag.py "..." --retriever dense --json answer.json
```

Порівняння щільного пошуку, BM25 і гібридного пошуку на одному запиті та на оцінювальному наборі:

```powershell
.venv\Scripts\python.exe src\retrieval\hybrid.py "When does the referee call a jump ball in basketball?"
.venv\Scripts\python.exe src\evaluation\retrievers.py
```

Тестування системи: агреговані метрики на золотому наборі tests/gold-set.jsonl, поведінкові та метаморфні тести:

```powershell
.venv\Scripts\python.exe src\evaluation\evaluate.py
.venv\Scripts\python.exe src\evaluation\behavior.py
.venv\Scripts\python.exe src\evaluation\metamorphic.py
```

Запити з ознаками ін'єкції промпта відхиляються фільтром src/generation/guard.py; параметр `--no-guard` скрипту rag.py вимикає фільтр.
