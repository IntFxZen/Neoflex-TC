# AI-агент для тестирования мобильных приложений

Мультиагентная система для сквозного (E2E) тестирования мобильных приложений.

## API-прототип генерации тест-кейсов

Прототип генерирует JSON тест-кейс из сценария на естественном языке с помощью локального
Ollama. Ответ ограничивается JSON Schema и проверяется Pydantic.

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

Ответ содержит `title`, `preconditions`, `steps` и `expected_result`. Статус
`PASS`/`FAIL` определяется после выполнения сценария. Температура — от 0 до 2.
Документация: `http://localhost:8000/docs`; проверка API: `GET /health`.
