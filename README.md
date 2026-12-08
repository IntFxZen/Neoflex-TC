# AI-агент для тестирования мобильных приложений

Мультиагентная система для сквозного (E2E) тестирования мобильных приложений.

## API-прототип генерации тест-кейсов

Прототип генерирует JSON тест-кейс из сценария на естественном языке с помощью локальной
Ollama. Pydantic-схема задаёт этапы SGR: краткое понимание сценария, извлечение требований,
проектирование шагов и трассировку каждого требования к проверяющим шагам. Ответ
ограничивается JSON Schema и дополнительно проверяется Pydantic, включая полноту
трассировки и существование указанных шагов.

### Запуск

1. Установите [Ollama](https://ollama.com/) и скачайте модель:

   ```powershell
   ollama pull qwen2.5:7b
   ```

2. Установите зависимости и запустите API из корня проекта:

   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   uvicorn app.main:app --reload
   ```

   Запустите Ollama локально. По умолчанию используются `http://localhost:11434/v1`
   и модель `qwen2.5:7b`. При необходимости задайте `OLLAMA_BASE_URL` и `OLLAMA_MODEL`.

3. Отправьте запрос:

   ```powershell
   Invoke-RestMethod -Method Post `
     -Uri http://localhost:8000/generate `
     -ContentType "application/json" `
     -Body '{"task":"Оформи заказ с промокодом и проверь сообщение об ошибке при недоступной сети","temperature":0.2}'
   ```

Ответ содержит `scenario_summary`, извлечённые `requirements`, `title`, `preconditions`,
`steps`, `requirement_coverage` и `expected_result`. Для каждого требования указаны
номера покрывающих его шагов (нумерация с 1). Статус `PASS`/`FAIL` определяется после
выполнения сценария. Температура — от 0 до 2.
Документация: `http://localhost:8000/docs`; проверка API: `GET /health`.
