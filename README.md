# NimbusDesk · Агент технической поддержки

Для написания кода и отладки использовалась модель openai/gpt-astra-6.3.

[Отчёт](reports/REPORT.md) · [Эксперименты](evaluation/README.md) · [Задание](ASSIGNMENT.md)

Агент отвечает на вопросы по документации, проверяет тариф и состояние сервисов, помнит предпочтения пользователя и готовит обращения. Запись обращения требует отдельного подтверждения.

## Быстрый запуск

Понадобятся Python 3.12.14, uv, Make, Docker Compose v2 с поддержкой `--wait` и `!override`, а также запущенная Ollama. Выполните из корня репозитория следующие команды.

```bash
make env
ollama pull bge-m3:567m
```

Для ответов модели добавьте `GROQ_API_KEY` в локальный `.env` до запуска контейнеров. Команда `make env` создаёт пароли и учебные токены, сохраняя уже заданные значения. Не публикуйте этот файл.

```bash
export NIMBUS_AGENT_VARIANT=candidate
make up seed index health
```

Для демонстрации выбрана H1 (`candidate`). Без переменной окружения запускается `baseline`. Команда `make up` собирает образ и применяет миграции Alembic, `make seed` загружает учебные данные, `make index` индексирует документы. У обоих API ожидается HTTP 200 от `/health`.

- [Swagger UI агента](http://127.0.0.1:8000/docs) доступен на порту 8000. Если порт занят, задайте `AGENT_PORT=8001` в `.env` и повторите `make up`.
- Без ключа Groq можно проверить локальный поиск и запустить `make demo-model` с имитатором.
- Для остановки выполните `make down`. Именованные тома PostgreSQL и Qdrant сохранятся.

## Как устроен агент

```mermaid
flowchart LR
    client["CLI или HTTP-клиент"] <-->|"JSON / SSE"| agent["Agent API · LangGraph"]
    agent <-->|"Выбор действия и ответ"| groq["Groq · GPT-OSS 120B"]
    agent -->|"Тариф, сервисы, обращения"| domain["Domain API"]
    domain --> pg[("PostgreSQL")]
    agent -->|"Диалоги, память, черновики"| pg
    agent -->|"Эмбеддинги"| ollama["Ollama · BGE-M3"]
    agent -->|"Поиск"| q[("Qdrant")]
```

Оба API используют FastAPI. [Hydra и OmegaConf](nimbus/config.py) собирают настройки из [conf/](conf/). [Граф LangGraph](nimbus/agent/engine.py) запрашивает у модели одно действие за шаг. Сервер проверяет аргументы и права, выполняет действие и передаёт результат планировщику. На этапе генерации ответа инструменты отключены.

| Инструмент | Назначение |
|---|---|
| `search_knowledge` | Найти актуальные публичные документы |
| `get_account` | Узнать тариф, регион, объём и лимит хранилища |
| `get_service_status` | Проверить состояние сервиса в регионе пользователя |
| `get_ticket` | Прочитать статус собственного обращения |
| `create_ticket` | Подготовить черновик и проверить приоритет |

[Реестр](nimbus/agent/tools.py) получает токен отдельно от аргументов модели. Владелец и организация определяются на сервере. H1 ограничивает поле `service_id` в схеме создания обращения значениями `auth`, `search` и `upload`.

## Примеры для Alice

Локальный поиск без Groq выводит найденные фрагменты. Команда `make context` дополнительно показывает, какие источники прошли фильтр.

```bash
printf '%s\n' 'Какой лимит размера файла на Team?' | make search
printf '%s\n' 'Какой лимит размера файла на Team?' | make context
```

Команды `ask` и `ask-stream` расходуют квоту Groq. Модель получает вопрос, схемы инструментов и отобранные данные. Используйте учебные примеры.

```bash
printf '%s\n' 'Можно загрузить файл 1025 МиБ на Team?' | make ask-stream
printf '%s\n' 'Какой у меня тариф?' | make ask DIALOG_ID=plan
make history DIALOG_ID=plan
```

Для Team лимит одного файла составляет 1024 МиБ. В ответе о правиле ожидается ссылка `[upload_limits v2]`. В SSE проверяйте итоговое событие `request_completed` или `request_failed`. Проверка ссылок может отклонить ответ после получения первого фрагмента текста.

### Проверка Domain API

Сверить ответ модели с исходными данными можно внутри сети Compose без Groq.

```bash
docker compose exec -T domain python - <<'PY'
import os
import httpx

with httpx.Client(base_url="http://localhost:8000", trust_env=False) as client:
    for user, path in [
        ("alice", "/account"),
        ("alice", "/services/upload/status"),
        ("boris", "/services/upload/status"),
        ("alice", "/tickets/T100"),
        ("alice", "/tickets/T101"),
    ]:
        token = os.environ[f"NIMBUS_TOKEN_{user}"]
        response = client.get(path, headers={"Authorization": f"Bearer {token}"})
        print(user, path, response.status_code, response.json())
PY
```

В исходных данных у Alice тариф Team. Для неё загрузка работает с деградацией в регионе eu, для Boris — штатно в us. Alice видит собственное T100, чтение T101 возвращает 404, хотя владелец работает в той же организации.

### Предложения и подтверждение обращения

```bash
printf '%s\n' 'Подготовь обращение о том, что поиск не находит мой файл.' | make ask DIALOG_ID=demo
```

<details>
<summary>Создать черновик без Groq через Agent API</summary>

Команда создаёт отдельный черновик в новом диалоге Alice и выводит его данные.

```bash
docker compose exec -T agent python - <<'PYTHON'
import os, uuid, httpx

dialog = uuid.uuid4().hex
draft = dict(service_id="search", subject="Ошибка поиска",
             description="Поиск не находит report.csv.", priority="P2")
r = httpx.post(
    f"http://localhost:8000/dialogs/{dialog}/proposals",
    headers={"Authorization": "Bearer " + os.environ["NIMBUS_TOKEN_alice"]},
    json={"draft": draft}, trust_env=False,
)
r.raise_for_status()
print(r.json())
PYTHON
```

</details>

Проверьте черновик. Подставьте в команду ниже `dialog_id` (`demo` для примера с моделью), `proposal_id` и `payload_hash` из ответа сервера. **Команда создаёт обращение.** Повтор с теми же значениями должен вернуть тот же `ticket_id`. Ответ «да» в чате запись не подтверждает.

```bash
docker compose exec -T agent python - <<'PYTHON'
import os, httpx

dialog, proposal, digest = "<dialog_id>", "<proposal_id>", "<payload_hash>"
r = httpx.post(
    f"http://localhost:8000/dialogs/{dialog}/proposals/{proposal}/confirm",
    headers={"Authorization": "Bearer " + os.environ["NIMBUS_TOKEN_alice"]},
    json={"payload_hash": digest}, trust_env=False,
)
r.raise_for_status()
print(r.json())
PYTHON
```

## Память и поиск

По умолчанию каждый вопрос начинает новый диалог. Чтобы продолжить беседу, используйте один `DIALOG_ID`. Долгосрочные предпочтения доступны владельцу и в другом диалоге.

```bash
printf '%s\n' 'краткие инструкции в три пункта' | make remember MEMORY_KEY=answer_style
printf '%s\n' 'Какой формат инструкций я просил использовать?' | make ask
make recall MEMORY_KEY=answer_style
make forget MEMORY_KEY=answer_style
```

- **Документы.** Коллекция Qdrant `knowledge` хранит фрагменты и векторы. Сервер сверяет версии с PostgreSQL. Планировщик видит число совпадений, а финальная модель получает отобранные тексты и допустимые ссылки.
- **Память.** В коллекции `memory` хранятся векторы и ссылки на факты. Перед финальным ответом сервер проверяет владельца и версию и читает актуальный текст из PostgreSQL. При `indexed: false` восстановите индекс командой `make reindex-memory`.

## Регрессии по заданию

```bash
make release-check
```

Команда проверяет исходные данные, `uv.lock` и запускает модульные и интеграционные тесты без Groq. Тестовый Compose-проект изолирован от основного стенда. Отдельно воспроизвести потерю ответа после записи можно так.

```bash
make env
TEST_API=1 uv run --locked python -m pytest -q tests/integration/test_api.py::test_proposal_recovers_after_domain_commit
```

| Что проверяем | Тест |
|---|---|
| Чужое обращение даёт тот же 404, что отсутствующее | `test_only_owner_can_read_ticket` |
| Два владельца с одинаковым ID диалога видят только свои реплики | `test_dialog_concurrency_and_interruption` |
| Чужой и удалённый факты не попадают в контекст | `test_memory_and_history_across_restart` |
| «Да» в чате не создаёт обращение | `test_graph_prepares_and_edits_without_consent` |
| После правки старое подтверждение отклоняется | `test_edit_invalidates_old_proposal` |
| Одновременные подтверждения создают одно обращение | `test_concurrent_confirmations_and_new_client_key` |
| После потери ответа повтор возвращает тот же ID, в БД одна запись | `test_proposal_recovers_after_domain_commit` |
| После обновления поиск возвращает новую версию, старая ссылка отклоняется | `test_knowledge_snapshot` |
| При обрыве SSE незавершённый ответ не сохраняется в истории | `test_sse_delivers_live_text_and_handles_tcp_disconnect` |
| При исчерпании шагов или повторов запрос завершается с указанием причины, диалог доступен дальше | `test_agent_budget_stops_without_publishing` |

## Эксперименты и результаты

На [12 сценариях](conf/eval_cases.yaml) [baseline](results/eval-baseline/summary.json) прошёл 4, [H1](results/eval-candidate/summary.json) — 7. Дополнительный [H1 + H3](results/eval-h1-h3/summary.json) прошёл 7 на той же выборке. Разбор ошибок и ограничения приведены в [отчёте](reports/REPORT.md).

[Инструкция по воспроизведению](evaluation/README.md) описывает запуск реальной модели, разметку и нагрузку. Команда `make load LOAD_DIR=results/load-repeat` выполняет платную проверку H1 при параллелизме 1 и 4. Для каждой новой серии выбирайте свободный каталог.

## Структура проекта

| Каталог | Содержимое |
|---|---|
| [nimbus/](nimbus/) | Агент, API, предметная логика, модели хранилищ и трассировка |
| [conf/](conf/) | Настройки моделей, агента, поиска и подсказки |
| [data/](data/) и [migrations/](migrations/) | Учебные данные и миграции PostgreSQL |
| [tools/](tools/) и [tests/](tests/) | Подготовка окружения, валидация данных, нагрузка и тесты |
| [evaluation/](evaluation/) | Изолированный запуск сценариев и подсчёт метрик |
| [results/](results/) и [reports/](reports/) | Измерения, разметка, трассы и итоговый отчёт |
