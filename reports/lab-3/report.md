# Звіт з лабораторної роботи №3

з дисципліни «Технології розроблення програмного забезпечення гібридних систем штучного інтелекту»

Проєкт «Довідник з правил спортивних ігор на основі RAG»

Виконали: ст. гр. ІПЗм-26-2 Шумейко А. О., Геньбач Р. М.

Перевірив: асистент кафедри ПІ Дашенков Дмитро Сергійович

## РОЗРОБЛЕННЯ RAG-СИСТЕМИ. ВЕКТОРНІ ПРЕДСТАВЛЕННЯ ДАНИХ

**Мета роботи:** побудова векторного індексу над попередньо підготовленим корпусом даних з використанням попередньо навченої моделі ембедингів.

## ХІД РОБОТИ

### 1 Постановка завдання

У роботі потрібно сформувати оцінювальний набір з пар «запит – релевантний чанк», обрати компактну попередньо навчену модель ембедингів з бібліотеки sentence-transformers і закодувати нею всі чанки корпусу з лабораторної роботи №2, побудувати над ними векторний індекс у сховищі Chroma разом з метаданими чанків, реалізувати скрипт пошуку п'яти найближчих чанків за запитом з командного рядка, виміряти показники Recall@5 і Recall@10 та підібрати параметри пошуку. Стан проєкту фіксується тегом lab-3.

### 2 Теоретичні відомості

Ембединг – відображення тексту у вектор фіксованої розмірності. Попередньо навчена модель ембедингів розміщує близькі за змістом тексти поруч у векторному просторі, тому пошук релевантного фрагмента зводиться до пошуку векторів, найближчих до вектора запиту. Близькість вимірюється косинусною подібністю, скалярним добутком або евклідовою відстанню; для нормованих векторів усі три міри дають однаковий порядок результатів.

Точний пошук порівнює запит з кожним вектором корпусу, тому на великих обсягах його замінюють пошуком наближених найближчих сусідів (ANN). Chroma використовує для цього граф HNSW: кожен вектор з'єднаний з кількома сусідами, а пошук рухається графом до найближчих вершин. Точність і швидкість пошуку залежать від трьох параметрів: кількості сусідів вершини max_neighbors, ширини пошуку під час побудови графа ef_construction і ширини пошуку під час запиту ef_search.

Якість пошуку оцінюється показником Recall@k – часткою запитів, для яких релевантний чанк потрапив до перших k результатів.

### 3 Оцінювальний набір

Оцінювальний набір містить 18 пар. Запити сформульовано вручну так, як їх поставив би вболівальник, що хоче з'ясувати правило: про футбол, баскетбол, волейбол, теніс, настільний теніс, бейсбол, хокей, американський футбол, бокс і легку атлетику. Запити записано власними словами, а не назвами обговорень; лише запити 7 і 11 близькі до назв своїх обговорень. Релевантний чанк для кожного запиту обирався вручну: серед обговорень, знайдених за ключовими словами запиту, прочитано повний текст і обрано чанк, що містить відповідь або цитату правила. Запити 2 і 3 мають спільний релевантний чанк 2525-5, бо відповідь на обидва міститься в одному переліку порушень, за які призначається вільний удар.

Набір збережено у файлі tests/eval-set.jsonl: кожен рядок містить запит query та ідентифікатор релевантного чанка chunk_id. Запити набору наведено в таблиці 1.

Таблиця 1 – Оцінювальний набір

| № | Запит | Релевантний чанк |
|---|---|---|
| 1 | Can player play with his leg in volleyball? | 719-0 |
| 2 | How long can goalkeeper keep the ball in football? | 2525-5 |
| 3 | Can I drop a ball to myself after free kick in football? | 2525-5 |
| 4 | Can a defender pick up the puck with his hand inside the goal crease? | 16884-0 |
| 5 | Can goalkeeper score a penalty kick in football? | 5186-0 |
| 6 | How long can be penalty series in football? | 24483-0 |
| 7 | What happens in a sprint race if one runner starts before the gun? | 30240-1 |
| 8 | How long can be additional time in football? | 730-0 |
| 9 | What count as an accidental touch in football? | 25042-2 |
| 10 | When does the referee call a jump ball in basketball? | 4580-0 |
| 11 | Can I hit the ball by throwing my racket in table tennis? | 15379-0 |
| 12 | What counts as a foot fault during a tennis serve? | 18806-1 |
| 13 | Can a baseball batter run to first base after a dropped third strike? | 16535-0 |
| 14 | How long does a team have to snap the ball in the NFL? | 17705-1 |
| 15 | Can a basketball player pass the ball to themselves off the backboard? | 324-0 |
| 16 | How do boxing judges score a round when there is no knockout? | 1172-2 |
| 17 | How does a super tie-break work instead of a third set in tennis? | 12039-0 |
| 18 | Is it enough for a fielder to step on the base while holding the ball to get a runner out? | 28868-0 |

### 4 Вибір моделі ембедингів

Для кодування обрано модель BAAI/bge-small-en-v1.5 з бібліотеки sentence-transformers. Модель має 33 млн параметрів і формує вектори розмірністю 384, як і поширена модель all-MiniLM-L6-v2, але приймає до 512 токенів тексту проти 256. Середній чанк корпусу містить 298 токенів, найдовший – 453, і 2260 з 3733 чанків довші за 256 токенів: all-MiniLM-L6-v2 відкинула б їхні закінчення, а bge-small-en-v1.5 кодує кожен чанк повністю. Корпус англомовний, тож англомовної моделі достатньо.

Автори моделі радять додавати до коротких запитів інструкцію «Represent this sentence for searching relevant passages:», а чанки кодувати без неї.

### 5 Побудова векторного індексу

Назву моделі, шлях до індексу, назву колекції, інструкцію для запитів і параметри HNSW винесено у файл config/index.json, який читають усі скрипти роботи.

Вміст файлу config/index.json:

```json
{
  "model": "BAAI/bge-small-en-v1.5",
  "index_path": "data/index",
  "collection": "chunks",
  "query_prefix": "Represent this sentence for searching relevant passages: ",
  "hnsw": {
    "space": "cosine",
    "ef_construction": 100,
    "ef_search": 100,
    "max_neighbors": 16
  }
}
```

Індекс будує скрипт src/embeddings/build_index.py. Він кодує тексти всіх чанків з data/chunks.jsonl у нормовані вектори й записує їх у колекцію Chroma разом з ідентифікатором чанка, текстом і метаданими з лабораторної роботи №2: doc_id, chunk_no, назвою та посиланням на обговорення. Перед побудовою старий індекс видаляється, тож повторний запуск не дублює записи, а будує індекс заново.

Текст скрипту build_index.py:

```python
import json
import shutil
import sys
import time
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

CONFIG = json.loads(Path("config/index.json").read_text(encoding="utf-8"))
BATCH = 1000


def folder_size(path):
    return sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file())


def main():
    source = Path(sys.argv[1] if len(sys.argv) > 1 else "data/chunks.jsonl")
    if not source.is_file():
        sys.exit(f"chunks file not found: {source}")
    chunks = [json.loads(line) for line in source.open(encoding="utf-8")]
    texts = [chunk["text"] for chunk in chunks]
    model = SentenceTransformer(CONFIG["model"])
    longest = max(len(model.tokenizer(text)["input_ids"]) for text in texts)

    started = time.perf_counter()
    vectors = model.encode(texts, batch_size=64, normalize_embeddings=True)
    encoded = time.perf_counter() - started

    shutil.rmtree(CONFIG["index_path"], ignore_errors=True)
    client = chromadb.PersistentClient(path=CONFIG["index_path"])
    collection = client.create_collection(
        CONFIG["collection"], configuration={"hnsw": CONFIG["hnsw"]}, embedding_function=None
    )
    for start in range(0, len(chunks), BATCH):
        part = chunks[start:start + BATCH]
        collection.add(
            ids=[chunk["id"] for chunk in part],
            embeddings=vectors[start:start + BATCH],
            documents=[chunk["text"] for chunk in part],
            metadatas=[
                {key: chunk[key] for key in ("doc_id", "chunk_no", "title", "link")} for chunk in part
            ],
        )

    print(f"model {CONFIG['model']}, max_seq_length {model.max_seq_length}, longest chunk {longest} tokens")
    print(f"vectors {collection.count()}, dimension {vectors.shape[1]}, encoded in {encoded:.1f} s")
    print(f"index {CONFIG['index_path']}: {folder_size(CONFIG['index_path']) / 2**20:.1f} MB")


if __name__ == "__main__":
    main()
```

Індекс містить 3733 вектори розмірністю 384 – по одному на кожен чанк корпусу; жоден чанк не довший за 512 токенів, тому всі закодовано без обрізання. Кодування корпусу на відеокарті зайняло 22,6 с. Каталог індексу data/index займає на диску 44,4 МБ. Більшу частину з них займає база SQLite, у якій Chroma зберігає тексти чанків, метадані, повнотекстовий індекс і журнал доданих векторів, а 4,9 МБ – файли графа HNSW.

Побудований індекс збережено в репозиторії в каталозі data/index.

### 6 Пошук найближчих чанків

Скрипт src/retrieval/search.py приймає запит з командного рядка, кодує його тією самою моделлю з інструкцією для запитів і виводить п'ять найближчих чанків з ідентифікаторами, оцінками подібності та назвами обговорень. Оцінка подібності обчислюється з відстані d, яку повертає Chroma: для косинусної відстані вона дорівнює 1 − d.

Текст скрипту search.py:

```python
import json
import sys
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

CONFIG = json.loads(Path("config/index.json").read_text(encoding="utf-8"))
TOP_K = 5


def similarity(distance):
    return 1 - distance / 2 if CONFIG["hnsw"]["space"] == "l2" else 1 - distance


def load():
    if not Path(CONFIG["index_path"]).is_dir():
        sys.exit(f"index not found: {CONFIG['index_path']}, run src/embeddings/build_index.py first")
    try:
        model = SentenceTransformer(CONFIG["model"], local_files_only=True)
    except OSError:
        model = SentenceTransformer(CONFIG["model"])
    collection = chromadb.PersistentClient(path=CONFIG["index_path"]).get_collection(CONFIG["collection"])
    return model, collection


def search(model, collection, query, k=TOP_K):
    vector = model.encode([CONFIG["query_prefix"] + query], normalize_embeddings=True)
    result = collection.query(
        query_embeddings=vector, n_results=k, include=["documents", "metadatas", "distances"]
    )
    return [
        {
            "id": chunk_id,
            "score": similarity(distance),
            "title": metadata["title"],
            "link": metadata["link"],
            "text": text,
        }
        for chunk_id, distance, metadata, text in zip(
            result["ids"][0], result["distances"][0], result["metadatas"][0], result["documents"][0]
        )
    ]


def main():
    query = " ".join(sys.argv[1:]).strip()
    if not query:
        sys.exit('usage: python src/retrieval/search.py "query"')
    model, collection = load()
    print(f"query: {query}")
    for rank, hit in enumerate(search(model, collection, query), 1):
        print(f"{rank}. {hit['id']:<10} {hit['score']:.3f}  {hit['title']}")


if __name__ == "__main__":
    main()
```

Роботу скрипту перевірено на чотирьох запитах з оцінювального набору (рисунок 1). На запит про гру ногою у волейболі потрібний чанк 719-0 стоїть першим, на запит про заступ під час подачі в тенісі потрібний чанк 18806-1 – другим. На запит про час на введення м'яча в гру в НФЛ потрібного чанка 17705-1 у п'ятірці немає, хоча четвертим знайдено чанк 17705-0 з того самого обговорення. На запит про тривалість доданого часу у футболі потрібного чанка 730-0 теж немає, але першим знайдено обговорення саме про доданий час, а решта чанків стосуються переважно додаткових таймів (extra time). Оцінки подібності знайдених чанків лежать у межах 0,73–0,84.

![Рисунок 1](fig1.png)

Рисунок 1 – Перевірка пошуку на прикладах запитів

### 7 Вимірювання Recall@k

Показники Recall@5 і Recall@10 обчислює скрипт src/evaluation/recall.py. Він зчитує вектори з побудованого індексу, кодує запити оцінювального набору з інструкцією і порівнює точний пошук перебором з пошуком у побудованому індексі data/index та в HNSW зі зміненими параметрами: max_neighbors 4 і 64, ef_construction 10, ef_search 10 і 500. Для кожного зміненого варіанта будується окрема тимчасова колекція з тими самими векторами.

Текст скрипту recall.py:

```python
import json
import sys
from pathlib import Path

import chromadb
import numpy as np
from sentence_transformers import SentenceTransformer

CONFIG = json.loads(Path("config/index.json").read_text(encoding="utf-8"))
KS = (5, 10)
BATCH = 1000
VARIANTS = [
    ("max_neighbors 4", {"max_neighbors": 4}),
    ("max_neighbors 64", {"max_neighbors": 64}),
    ("ef_construction 10", {"ef_construction": 10}),
    ("ef_search 10", {"ef_search": 10}),
    ("ef_search 500", {"ef_search": 500}),
]


def recall(found, expected, k):
    return sum(chunk_id in ids[:k] for ids, chunk_id in zip(found, expected)) / len(expected)


def exact(vectors, ids, queries):
    order = np.argsort(-(queries @ vectors.T), axis=1)[:, :max(KS)]
    return [[ids[i] for i in row] for row in order]


def hnsw(client, vectors, ids, queries, change):
    collection = client.create_collection(
        "variant", configuration={"hnsw": {**CONFIG["hnsw"], **change}}, embedding_function=None
    )
    for start in range(0, len(ids), BATCH):
        collection.add(ids=ids[start:start + BATCH], embeddings=vectors[start:start + BATCH])
    found = collection.query(query_embeddings=queries, n_results=max(KS), include=[])["ids"]
    client.delete_collection("variant")
    return found


def main():
    source = Path(sys.argv[1] if len(sys.argv) > 1 else "tests/eval-set.jsonl")
    if not source.is_file():
        sys.exit(f"eval set not found: {source}")
    if not Path(CONFIG["index_path"]).is_dir():
        sys.exit(f"index not found: {CONFIG['index_path']}, run src/embeddings/build_index.py first")
    pairs = [json.loads(line) for line in source.open(encoding="utf-8")]
    expected = [pair["chunk_id"] for pair in pairs]
    collection = chromadb.PersistentClient(path=CONFIG["index_path"]).get_collection(CONFIG["collection"])
    stored = collection.get(include=["embeddings"])
    ids, vectors = stored["ids"], np.array(stored["embeddings"])
    model = SentenceTransformer(CONFIG["model"])
    client = chromadb.EphemeralClient()

    queries = model.encode([CONFIG["query_prefix"] + pair["query"] for pair in pairs], normalize_embeddings=True)
    indexed = collection.query(query_embeddings=queries, n_results=max(KS), include=[])["ids"]
    runs = [("exact", exact(vectors, ids, queries)), (CONFIG["index_path"], indexed)]
    runs += [(name, hnsw(client, vectors, ids, queries, change)) for name, change in VARIANTS]

    print(f"pairs {len(pairs)}, vectors {len(ids)}")
    print(f"{'search':<20}" + "".join(f"{f'R@{k}':>7}" for k in KS))
    for name, found in runs:
        print(f"{name:<20}" + "".join(f"{recall(found, expected, k):>7.0%}" for k in KS))

    print(f"missed in top-{min(KS)} with {CONFIG['index_path']}:")
    for pair, found in zip(pairs, indexed):
        if pair["chunk_id"] in found[:min(KS)]:
            continue
        rank = found.index(pair["chunk_id"]) + 1 if pair["chunk_id"] in found else f">{max(KS)}"
        print(f"  {pair['chunk_id']:<10} rank {rank:<4} top-1 {found[0]:<10} {pair['query']}")


if __name__ == "__main__":
    main()
```

Результати прогону наведено в таблиці 2 і на рисунку 2.

Таблиця 2 – Recall@5 і Recall@10 за різних параметрів пошуку

| Пошук | Recall@5 | Recall@10 |
|---|---|---|
| точний перебір | 56 % | 67 % |
| індекс data/index | 56 % | 67 % |
| max_neighbors 4 | 50 % | 67 % |
| max_neighbors 64 | 56 % | 67 % |
| ef_construction 10 | 56 % | 67 % |
| ef_search 10 | 44 % | 56 % |
| ef_search 500 | 56 % | 67 % |

![Рисунок 2](fig2.png)

Рисунок 2 – Вимірювання Recall@5 і Recall@10

Побудований індекс data/index дає ті самі значення Recall, що й точний перебір: релевантний чанк потрапляє до перших п'яти результатів для 10 з 18 запитів (Recall@5 = 56 %) і до перших десяти – для 12 (Recall@10 = 67 %). У config/index.json записано типові значення параметрів HNSW у Chroma, змінено лише метрику на cosine. Збільшення max_neighbors до 64 та ef_search до 500 значень не змінює, бо точності перебору досягнуто вже з типовими параметрами. Зменшення параметрів результат погіршує: з max_neighbors 4 Recall@5 знизився до 50 %, з ef_search 10 – Recall@5 до 44 % і Recall@10 до 56 %, бо бідніший граф або вужчий пошук пропускають частину найближчих чанків. Зменшення ef_construction до 10 у цьому прогоні значень не змінило. Результати ослаблених варіантів залежать від побудови графа й за повторних побудов відрізнялися від прогону до прогону. Тому типові параметри залишено без змін.

Релевантний чанк не потрапив до перших п'яти результатів для восьми запитів: 2, 3, 6, 8, 9, 10, 13 і 14 (рисунок 2). Для запитів 6 і 14 потрібний чанк посів шосте і сьоме місця, для решти він не потрапив навіть до першої десятки. Порівняння текстів потрібних і знайдених чанків показує, що причини промахів здебільшого повторюються.

Часто відповідь лежить в обговоренні, яке за назвою й основним текстом зовсім про інше. Для запитів 2 і 3 це лише один рядок у довгому переліку порушень, за які призначається вільний удар, і спільних слів із запитом там майже немає. Для запиту 8 потрібне обговорення про те, як загалом відраховується час матчу, а доданий час – тільки частина пояснення, тож першим знайдено обговорення, де доданий час є головною темою. Для запиту 14 потрібний чанк присвячений мінімальній кількості гравців на полі, а правило про 40 і 25 секунд згадано в ньому мимохідь, тоді як першим знайдено текст прямо про затримку гри, снеп і ті самі 40/25 секунд.

Буває й навпаки, коли збіг слів є, а ситуація інша. Для запиту 13 знайдений чанк майже дослівно повторює «run for first base», хоча обговорення в ньому про foul tip на другому страйку, а відповідь на запит сказано лише мимохідь. Для запиту 10 перший знайдений текст містить і слово «basketball», і витяг з правил про «jump ball», а потрібний розбирає конкретний епізод гри й слова «basketball» взагалі не має.

Заважає й те, що одне поняття можна назвати різними словами. У запиті 6 вжито «penalty series», а в потрібному чанку стоїть офіційний термін «kicks from the penalty mark», тоді як перший знайдений чанк багато говорить про тривалість матчу й теж згадує пенальті. Для запиту 9 відповідь розбита на кілька чанків одного обговорення, і вище опинився той, де слово із запиту трапляється частіше: у знайденому чанку 25042-4 «accidental» і «accidentally» трапляються шість разів, а в потрібному 25042-2 – лише раз.

Водночас частина промахів умовна. У наборі для кожного запиту позначено лише один релевантний чанк, але відповідь, хоч і неповна, трапляється й в інших місцях корпусу, і пошук іноді ставить першим саме такий чанк. Для запиту 2 перший знайдений чанк 9151-0 обговорює інше питання – скільки воротар може чекати, перш ніж узяти м'яч у руки, – проте наприкінці цитує те саме правило про шість секунд, що й потрібний чанк. Для запиту 13 знайдений чанк присвячений foul tip, але в одній з відповідей прямо сказано, що бігти на першу базу можна лише після невпійманого третього страйку. Умов, за яких це дозволено (перша база вільна або вже два аути), там немає, а в потрібному чанку вони наведені. Для запиту 10 перший текст розбирає м'яч, що зупинився на кільці, і цитує пункт правил NBA, за яким тоді призначають «jump ball». Це лише один окремий випадок, тоді як потрібний чанк дає основне правило: «jump ball» призначають, коли м'яч одночасно тримають двоє суперників. Для запиту 14 знайдений текст про затримку гри згадує штраф «40/25 секунд» перед снепом, але не пояснює, що це час, за який команда має розіграти м'яч, а потрібний чанк прямо називає 40- і 25-секундний ігровий годинник. За суворого підрахунку такі випадки є промахами, хоча частину відповіді можна отримати й з них, тому отримані значення Recall є оцінкою знизу.

## ВИСНОВКИ

У роботі сформовано оцінювальний набір з 18 пар «запит – релевантний чанк» і побудовано векторний індекс корпусу в Chroma. Для кодування обрано модель BAAI/bge-small-en-v1.5: вона формує вектори тієї самої розмірності 384, що й all-MiniLM-L6-v2, але кодує чанки довжиною до 512 токенів без обрізання, а більшість чанків корпусу довші за 256 токенів. Індекс містить 3733 вектори і займає на диску 44,4 МБ. Скрипт пошуку повертає п'ять найближчих чанків з ідентифікаторами та оцінками подібності.

На оцінювальному наборі пошук дає Recall@5 = 56 % і Recall@10 = 67 %. Підбір параметрів HNSW цих значень не покращив, бо побудований індекс уже дає той самий Recall, що й точний перебір, тож якість пошуку обмежують модель, формулювання запитів і розмітка з одним релевантним чанком на запит, а не індекс. Пошук промахується здебільшого тоді, коли відповідь захована в обговоренні на іншу тему, коли збіг слів веде до схожої, але іншої ситуації, або коли запит і корпус називають те саме різними словами. Оскільки відповідь часто трапляється в кількох чанках, отримані значення Recall є оцінкою знизу.

## ПОСИЛАННЯ НА РЕПОЗИТОРІЙ

Репозиторій проєкту: https://github.com/NureShumeikoAnton/rag-project-shumeiko

Стан проєкту після лабораторної роботи №3: тег lab-3, https://github.com/NureShumeikoAnton/rag-project-shumeiko/tree/lab-3

## ДЕКЛАРАЦІЯ ЩОДО ВИКОРИСТАННЯ ІНСТРУМЕНТІВ ШТУЧНОГО ІНТЕЛЕКТУ

Під час виконання роботи використано агент Claude Code 2.1.348 з моделлю Claude Opus 5.5 (claude-opus-5-5) компанії Anthropic.

ШІ допомагав під час аналізу матеріалу, добору чанків, виконання попередніх розрахунків для коригування запитів, групування та формалізації спостережень. ШІ перевірив оформлення підсумкового звіту.

ШІ полегшив пошук релевантних статей і документації за темою роботи та допомагав в оформленні висновків.

ШІ допомагав у написанні скриптів пошуку, побудови індексу та вимірювання Recall за попередньо наданими алгоритмами.

Для перевірки роботи ШІ було попередньо виконано статичний аналіз створеного коду та перевірено результати його виконання. Висновки, які зробив ШІ щодо порівняльного аналізу, також було перевірено та скориговано.

Під час роботи ШІ значно пришвидшив і полегшив пошук та порівняння пар «запит – відповідь» у корпусі, а також аналіз промахів пошуку.

## ПЕРЕЛІК ДЖЕРЕЛ

1. Reimers N., Gurevych I. Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks // Proceedings of EMNLP-IJCNLP 2019. 2019. P. 3982–3992.

2. Xiao S., Liu Z., Zhang P., Muennighoff N. C-Pack: Packaged Resources To Advance General Chinese Embedding. 2023. URL: https://doi.org/10.48550/arXiv.2309.07597 (дата звернення: 16.12.2026).

3. Malkov Yu. A., Yashunin D. A. Efficient and Robust Approximate Nearest Neighbor Search Using Hierarchical Navigable Small World Graphs // IEEE Transactions on Pattern Analysis and Machine Intelligence. 2020. Vol. 42, no. 4. P. 824–836.

4. Sentence Transformers Documentation. URL: https://www.sbert.net/ (дата звернення: 16.12.2026).

5. BAAI/bge-small-en-v1.5 – Hugging Face. URL: https://huggingface.co/BAAI/bge-small-en-v1.5 (дата звернення: 16.12.2026).

6. Chroma Docs. URL: https://docs.trychroma.com/ (дата звернення: 16.12.2026).
