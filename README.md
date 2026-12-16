# Извлечение максимальной цены покупателя из диалогов

Для каждого диалога нужно вернуть максимальную цену, которую покупатель назвал
или обозначил как приемлемую, строго в том виде, как она написана в сообщении,
или `NONE`.

## Ноутбуки

Подробнее про каждый этап можно почитать в `notebooks/`

Чистосердечно признаюсь, что на момент 22:14 16 декабря по МСК они полностью навайбкожены
Я вычищал старую версию ноутбуков от слопа и приводил в читабельный вид, однако
после новых правок DeepSeek успешно перечеркнул все мои старания и перезаписал файлы.
Я планирую позже снова их вычистить, однако за два часа до дедлайна 
не вижу возможности вычистить на достойном уровне.

## Текущий результат

Текущая конфигурация: 29 признаков. 28 ручных и один генерируемый с помьшью BERT-модели (`cointegrated/rubert-tiny2`). Confidence threshold - `0.311380`.

| Метрика | OOF train |
|---|---:|
| official macro-F1 | **0.8269** |
| Goods | 0.8957 | 
| Transport | 0.9010 |
| Realty | 0.8430 | 
| Services | 0.6679 |

## Структура репозитория

- `candidate_recall.py` - генератор кандидатов цен из реплик покупателя.
- `features.py` - построение матрицы признаков и провайдеры score-таблиц.
- `classifier.py` - 5-фолдовая OOF-тренировка GBM, поиск порога, сборка bundle.
- `bert_span_scorer.py` - обучение и скоринг span-модели `rubert-tiny2`.
- `predict.py` - live-предсказание по сохранённому bundle.
- `answer.csv` - готовый ответ для `data/test.csv`.
- `artifacts/tiny2-role-29/` - обученный bundle для предсказания (вес `encoder.pt` хранится через Git LFS).
- `architecture.md` - описание пайплайна.
- `HANDOFF.md` - текущее состояние, измерения и история изменений.
- `notebooks/` - русскоязычные разборы данных, признаков, моделей и пайплайна.
- `openspec/` - спецификации, изменения и протоколы измерений.

## Зависимости

Используется Python 3.13. Библиотеки и версии см. в `requirements.txt`:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Для ноутбуков дополнительно нужен Jupyter (`pip install jupyter`). При первом
запуске `bert_span_scorer.py` скачивает веса `cointegrated/rubert-tiny2` с
Hugging Face.

## Запуск решения

Для получения `answer.csv` нужен только `test.csv` из исходного архива.
Положите исходные файлы в каталог `data/`:

```bash
mkdir -p data
unzip Данные_для_кандидатов.zip -d data/
```

Все команды выполняются из корня репозитория.

### Быстрый путь: предсказание из готового bundle

Обученный bundle уже лежит в `artifacts/tiny2-role-29/`, но `encoder.pt`
хранится через Git LFS. После клонирования репозитория подтяните его и
запустите предсказание без обучения моделей:

```bash
git lfs install
git lfs pull
python predict.py --input data/test.csv --output answer.csv \
  --artifacts artifacts/tiny2-role-29 --device auto
```

Ниже описано полное воспроизведение с обучением энкодера и сборкой bundle с нуля.

### 1. Проверка генератора кандидатов

```bash
python candidate_recall.py
```

Ожидаемые floors recall: train `0.9810`, val `0.9763`.

### 2. Таблицы скоринга энкодера

Обучение `rubert-tiny2` удобно выполнять на GPU (в работе использовался Colab
T4). Команды создают `scores/` и `models/` при необходимости.

```bash
# OOF-таблица на train для 5 диалоговых фолдов
python bert_span_scorer.py --oof tiny2 --role-markers \
  --out scores/tiny2_role_oof_train.csv

# Полная модель на train + val-таблица и чекпоинт
python bert_span_scorer.py --val tiny2 --role-markers \
  --out scores/tiny2_role_val.csv \
  --save-model models/tiny2_role_fulltrain.pt
```

### 3. Сборка классификатора

```bash
python classifier.py --train-only --role-markers \
  --bert-scores scores/tiny2_role_oof_train.csv \
  --bert-model models/tiny2_role_fulltrain.pt \
  --save-artifacts artifacts/tiny2-role-29
```

### 4. Получение `answer.csv`

```bash
python predict.py --input data/test.csv --output answer.csv \
  --artifacts artifacts/tiny2-role-29 --device auto
```

Команда пишет CSV с заголовком `chat_id,target_price`.
## Как проверялось качество до отправки

1. **Recall кандидатов.** `candidate_recall.py` измеряет точное совпадение
   эталонной цены с множеством кандидатов на train и val. Порог: train не ниже
   `0.9810`, val не ниже `0.9763`.
2. Встроенные проверки запускаются командами:

   ```bash
   python classifier.py --selfcheck
   python predict.py --selfcheck
   python bert_span_scorer.py --selfcheck
   python bert_span_scorer.py --smoke tiny2
   ```

3. **OOF train.** `classifier.py --train-only` обучает TF-IDF/LR и GBM на
   `GroupKFold(5)` по `chat_id`, считает OOF-скор каждого кандидата и выбирает
   один глобальный порог `NONE` по официальной метрике. Валидация в этом
   режиме не читается.
4. **Однократная validation.** Финальная конфигурация один раз оценивается на
   `val.csv` с замороженным порогом:

   ```bash
   python classifier.py \
     --bert-scores scores/tiny2_role_oof_train.csv \
     --bert-val-scores scores/tiny2_role_val.csv
   ```

   Для текущей конфигурации это дало macro-F1 `0.8263`. Повторно запускать
   validation для подбора решений не следует.

## Мыслительный процесс

После небольшого ресерча и опыта по курсу Information Retrieval думал делать каскадную систему.
Сначала регулярными выражениями выбираем каднидатов. Recall оказался около 0.98, на чем я решил что его вполне достаточно. Потом на уровне сообщений в которых находятся кандидаты и отдельно на уровне всего диалогов составил фичи (фичи полностью придуманы ИИ. Я хотел бы их исследовать и придумать вручную, но сессия не оставила времени).

После этого напрашивался маленький BERT, и я его вставил, однако маленький BERT, в силу своей маленькости, иногда давал кандидату, который меньше по абсолютному значению, больший скор, чем таргету. Условно говоря:

| Кандидат | Score |
|---|---:|
| 450 (таргет) | 0.2 |
| 300 | 0.8 | 

После чего я понял, что не стоит последнюю стадию отдавать исключительно на откуп BERT, поэтом 
опустил его до уровня ещё одной фичи, на котором обучается градиентный бустинг, чтобы score был одной из многих фич, а не финальным ответом.

## Использование ИИ

При работе над данным репозиторием использовался DeepSeek V4.1 1214