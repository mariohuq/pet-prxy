# LLM NER-Masking Proxy

Легковесный **прокси-сервер** для OpenAI-совместимых LLM API, который автоматически находит и маскирует персональные данные (PII) и чувствительные сущности в текстовых промптах перед отправкой в LLM, а затем прозрачно восстанавливает их в ответе модели — включая режим потоковой передачи (**SSE streaming**).

## Ключевые возможности

- **Совместимость с OpenAI API:** достаточно заменить `base_url` в клиенте (Python SDK, LangChain, curl и др.).
- **Гибридный NER-движок:**
  - **Regex-слой** — мгновенное и детерминированное извлечение структурированных данных (ИНН, СНИЛС, номера карт, телефоны, email, токены и др.).
  - **ML-слой** — локальная модель [**OpenAI Privacy Filter**](https://huggingface.co/openai/privacy-filter) (`openai/privacy-filter`, 1.5B total / 50M active MoE, контекст до 128k токенов), дообученная на синтетическом датасете с русскоязычными текстами.
- **Двустороннее маскирование и Streaming Unmasking:** сущности заменяются на детерминированные плейсхолдеры (например, `[PRIVATE_PERSON_1]`, `[PRIVATE_PHONE_1]`) и восстанавливаются обратно в ответе LLM «на лету», даже если плейсхолдер разбит между несколькими SSE-чанками.
- **Консистентность в рамках сессии:** таблица соответствий (`плейсхолдер ↔ оригинал`) хранится в **SQLite** с привязкой к `session_id` — одна и та же сущность получает одинаковый токен на протяжении всего диалога.
- **Полный аудит:** тексты всех входящих запросов (исходных и замаскированных) и ответов модели логируются в **SQLite**.
- **Простой деплой:** всё приложение, веса модели и база SQLite упакованы в **один Docker-контейнер**, управляемый через переменные окружения.

## Архитектура

### Поток обработки запроса и ответа

```mermaid
flowchart LR
    Client["Клиент (OpenAI SDK / App)"]

    subgraph Container["Docker-контейнер (FastAPI + Uvicorn)"]
        API["API Gateway<br/>/v1/chat/completions"]
        
        subgraph NER["Гибридный NER-пайплайн"]
            Regex["Regex-детектор"]
            Model["OpenAI Privacy Filter<br/>(RU fine-tuned)"]
        end

        Masker["Masker<br/>(замена на плейсхолдеры)"]
        StreamUnmasker["Unmasker +<br/>SSE Stream Buffer"]
        DB[("SQLite<br/>• entity_mappings (by session_id)<br/>• audit_logs")]
    end

    LLM["Upstream LLM API<br/>(OpenAI / совместимый)"]

    Client -->|"1. Запрос (текст + X-Session-Id)"| API
    API -->|"2. Текст промпта"| NER
    Regex --> Model
    Model -->|"3. Найденные спаны (BIOES)"| Masker
    Masker <-->|"4. Чтение/запись маппинга"| DB
    Masker -->|"5. Замаскированный запрос"| LLM
    LLM -->|"6. Ответ (JSON / SSE Stream)"| StreamUnmasker
    StreamUnmasker <-->|"7. Загрузка маппинга"| DB
    StreamUnmasker -->|"8. Размаскированный ответ"| Client
    API -.->|"Аудит запросов и ответов"| DB
```

### Как работают ключевые компоненты

1. **Гибридный NER-пайплайн (Regex + `openai/privacy-filter`):**
   - Сначала текст проходит через набор регулярных выражений для точного захвата формальных идентификаторов (российские реквизиты, номера документов, ключи доступа).
   - Затем текст обрабатывается локальной bidirectional token-classification моделью **OpenAI Privacy Filter** (дообученной на русском синтетическом датасете), которая декодирует контекстные сущности (`private_person`, `private_address`, `private_email`, `private_phone`, `private_url`, `private_date`, `account_number`, `secret`) с помощью constrained BIOES-декодирования.
   - Пересекающиеся спаны объединяются с приоритетом более специфичного совпадения.
2. **Сессионный маппинг (SQLite):**
   - Для каждого `session_id` (передается в HTTP-заголовке `X-Session-Id` или генерируется автоматически) в SQLite хранится словарь соответствий.
   - Если в первом сообщении встретилось «Иван Петров» → `[PRIVATE_PERSON_1]`, то в последующих сообщениях той же сессии «Иван Петров» снова получит `[PRIVATE_PERSON_1]`.
3. **Потоковое размаскирование (SSE Stream Buffer):**
   - При `stream=True` LLM может прислать плейсхолдер по частям (например, `[PRIVATE_`, `PERSON_1`, `]`).
   - Буфер отслеживает открывающий символ `[` и удерживает потенциальный плейсхолдер до получения `]` (или до несовпадения с шаблоном), после чего мгновенно подставляет оригинальное значение и отправляет чанк клиенту.
4. **Аудит-логирование (SQLite):**
   - Все исходные и замаскированные тексты запросов, а также ответы модели сохраняются в таблицу `audit_logs` с меткой времени и `session_id` для последующего контроля и разбора инцидентов.

### Схема базы данных

```mermaid
erDiagram
    entity_mappings {
        INTEGER id PK "AUTOINCREMENT"
        TEXT session_id UK "ID сессии (из X-Session-Id)"
        TEXT entity_type "Тип сущности (private_person, private_phone и др.)"
        TEXT placeholder "Плейсхолдер (например, [PRIVATE_PERSON_1])"
        TEXT original_value UK "Исходное значение сущности"
        DATETIME created_at "Метка времени создания"
    }

    audit_logs {
        INTEGER id PK "AUTOINCREMENT"
        TEXT session_id "ID сессии (из X-Session-Id)"
        TEXT model "Имя модели LLM"
        TEXT raw_request "Исходный текст запроса"
        TEXT masked_request "Замаскированный запрос в LLM"
        TEXT masked_response "Замаскированный ответ от LLM"
        TEXT unmasked_response "Размаскированный ответ клиенту"
        BOOLEAN is_stream "Режим потоковой передачи (SSE)"
        DATETIME created_at "Метка времени запроса"
    }

    entity_mappings }o--o{ audit_logs : "связаны по session_id"

```

### Диаграмма классов и модулей

```mermaid
classDiagram
    namespace config {
        class Config {
            +str upstream_base_url
            +str upstream_api_key
            +str model_path
            +str sqlite_db_path
            +str session_header
            +bool enable_audit_log
            +str host
            +int port
            +str log_level
            +from_env() Config
        }
    }

    namespace api {
        class api {
            +lifespan(app) AsyncContextManager
            +chat_completions(request, x_session_id) Response
            +extract_or_create_session_id(headers) str
        }
    }

    namespace ner {
        class EntitySpan {
            +int start
            +int end
            +str entity_type
            +str text
            +str source
        }

        class RegexDetector {
            +dict patterns
            +detect(text) list~EntitySpan~
        }

        class PrivacyFilterModel {
            +str model_path
            +load_model() None
            +predict(text) list~EntitySpan~
            -decode_bioes(tokens, logits) list~EntitySpan~
        }

        class NERPipeline {
            +RegexDetector regex_detector
            +PrivacyFilterModel ml_model
            +extract_entities(text) list~EntitySpan~
            -merge_overlapping_spans(regex_spans, ml_spans) list~EntitySpan~
        }
    }

    namespace masking {
        class Masker {
            +NERPipeline ner
            +SQLiteRepository repo
            +mask_messages(session_id, messages) tuple
            -mask_text(session_id, text) str
        }

        class Unmasker {
            +SQLiteRepository repo
            +unmask_text(session_id, text) str
            +unmask_response(session_id, payload) dict
            +unmask_stream(session_id, chunks) AsyncGenerator
        }

        class SSEStreamBuffer {
            +dict mapping
            +str buffer
            +feed(chunk) str
            +flush() str
            -is_potential_placeholder(text) bool
        }
    }

    namespace upstream {
        class UpstreamClient {
            +AsyncClient http_client
            +str base_url
            +send_request(payload, auth_header) dict
            +stream_request(payload, auth_header) AsyncGenerator
        }
    }

    namespace storage {
        class SQLiteRepository {
            +str db_path
            +init_db() None
            +get_or_create_placeholder(session_id, entity_type, original_value) str
            +get_session_mappings(session_id) dict
            +save_audit_log(session_id, model, raw_req, masked_req, masked_res, unmasked_res, is_stream) None
        }
    }

    FastAPIApp --> Config : читает конфигурацию
    FastAPIApp --> Masker : маскирует запрос
    FastAPIApp --> UpstreamClient : проксирует в LLM
    FastAPIApp --> Unmasker : размаскирует JSON / SSE-поток
    FastAPIApp --> SQLiteRepository : пишет аудит-логи

    NERPipeline --> RegexDetector : слой регулярок
    NERPipeline --> PrivacyFilterModel : слой сетки
    NERPipeline ..> EntitySpan : возвращает

    Masker --> NERPipeline : извлекает спаны
    Masker --> SQLiteRepository : читает/пишет маппинг
    Unmasker --> SQLiteRepository : загружает маппинг
    Unmasker ..> SSEStreamBuffer : создаёт на каждый стрим
```

## Ограничения

- **Только текст:** прокси обрабатывает исключительно текстовые сообщения (`messages[].content` строкового формата) и текстовые ответы модели.
- **Не поддерживаются:** PDF-файлы, изображения (Vision / multimodal), аудио, бинарные вложения и файлы.

## Быстрый старт (Docker)

Проект разворачивается как единый Docker-контейнер.

### Сборка образа

```bash
docker build -t pet-prxy:latest .
```

### Запуск контейнера

```bash
docker run -d \
  --name pet-prxy \
  -p 8000:8000 \
  -v $(pwd)/data:/app/data \
  -e UPSTREAM_BASE_URL="https://api.openai.com/v1" \
  -e UPSTREAM_API_KEY="sk-your-upstream-api-key" \
  -e MODEL_PATH="/app/models/openai-privacy-filter-ru" \
  -e SQLITE_DB_PATH="/app/data/proxy.db" \
  -e LOG_LEVEL="INFO" \
  pet-prxy:latest
```

## Переменные окружения

| Переменная | Обязательна | По умолчанию | Описание |
| :--- | :---: | :--- | :--- |
| `UPSTREAM_BASE_URL` | Да | `https://api.openai.com/v1` | URL целевого OpenAI-совместимого API |
| `UPSTREAM_API_KEY` | Нет* | — | API-ключ upstream-провайдера (если не задан, пробрасывается заголовок `Authorization` клиента) |
| `MODEL_PATH` | Да | `/app/models/privacy-filter-ru` | Путь к весам дообученной модели `openai/privacy-filter` |
| `SQLITE_DB_PATH` | Нет | `/app/data/proxy.db` | Путь к файлу базы данных SQLite (маппинг + аудит-логи) |
| `SESSION_HEADER` | Нет | `X-Session-Id` | HTTP-заголовок для идентификации сессии диалога |
| `ENABLE_AUDIT_LOG` | Нет | `true` | Включение/отключение записи текстов запросов и ответов в SQLite |
| `HOST` | Нет | `0.0.0.0` | Хост для запуска Uvicorn |
| `PORT` | Нет | `8000` | Порт прокси-сервера |
| `LOG_LEVEL` | Нет | `INFO` | Уровень логирования (`DEBUG`, `INFO`, `WARNING`, `ERROR`) |

## Пример использования

Для интеграции достаточно указать адрес прокси в `base_url` стандартного OpenAI SDK и передать заголовок `X-Session-Id` для сохранения контекста маскирования между сообщениями.

```python
from openai import OpenAI

client = OpenAI(
    api_key="sk-your-key-or-dummy",
    base_url="http://localhost:8000/v1",
    default_headers={"X-Session-Id": "user-dialog-42"},
)

# Обычный или потоковый (stream=True) запрос
stream = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[
        {
            "role": "user",
            "content": "Подготовь краткое письмо, получатель: Иван Петров (+7 999 123-45-67) о переносе встречи.",
        }
    ],
    stream=True,
)

for chunk in stream:
    delta = chunk.choices[0].delta.content
    if delta:
        print(delta, end="", flush=True)
```

**Что происходит под капотом:**
1. В LLM уходит: `Подготовь краткое письмо, получатель: [PRIVATE_PERSON_1] ([PRIVATE_PHONE_1]) о переносе встречи.`
2. LLM отвечает, используя `[PRIVATE_PERSON_1]` и `[PRIVATE_PHONE_1]`.
3. Прокси в реальном времени подставляет обратно `Иван Петров` и `+7 999 123-45-67`, и клиент получает готовый текст.

## Структура базы данных (SQLite)

База данных инициализируется автоматически при первом запуске контейнера и содержит две основные таблицы:

- `entity_mappings` — хранит соответствия `(session_id, entity_type, placeholder, original_value, created_at)` с уникальным индексом по `(session_id, original_value)`.
- `audit_logs` — хранит историю обращений `(id, session_id, model, raw_request, masked_request, masked_response, unmasked_response, is_stream, created_at)`.

## Стек технологий

- **Backend:** Python 3, FastAPI, Uvicorn, HTTPX (асинхронный прокси-клиент)
- **NER / PII:** `regex` + `openai/privacy-filter` (fine-tuned RU)
- **Хранилище:** SQLite (`aiosqlite`)
- **Деплой:** Docker