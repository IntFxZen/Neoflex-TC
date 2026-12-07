import json
import os

from fastapi import FastAPI, HTTPException
from openai import APIError, AsyncOpenAI
from pydantic import BaseModel, Field, ValidationError
from fastapi.responses import JSONResponse


OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")

SYSTEM_PROMPT = """<role>
Ты — профессиональный тестировщик мобильных приложений, специализирующийся на воспроизводимых функциональных проверках.
</role>

<task>
По пользовательскому сценарию составь воспроизводимый тест-кейс для мобильного приложения.
</task>

<context>
Сценарий передан в поле "scenario" JSON-сообщения пользователя. Используй его как единственный источник требований и фактов.
</context>

<requirements>
1. Сохраняй целевую операцию, условия и порядок действий из сценария; не заменяй один процесс другим.
2. Используй только факты из сценария. Не выдумывай товары, учётные данные, коды, временные значения, предусловия, состояния, тексты сообщений или бизнес-правила. Указывай только явно заданные или необходимые предусловия; иначе оставляй массив пустым.
3. Декомпозируй сценарий в короткие последовательные шаги. Включи каждое запрошенное действие и каждую проверку отдельным шагом; добавляй только необходимые переходы к целевому экрану.
4. Для каждого шага укажи непустой наблюдаемый результат. Если точный текст сообщения не задан, пиши только "Отображается сообщение об ошибке", без выдуманной цитаты.
5. Для повторной попытки не предполагай, что первая операция завершилась успешно; проверь именно условие повтора, указанное в сценарии. Сохраняй негативные условия и события вроде потери сети.
6. Не добавляй проверку, которой нет в запросе, и не оставляй запрошенную проверку только в expected_result: она должна быть шагом. Не утверждай, что тест уже выполнен на устройстве.
7. Пиши все текстовые значения на русском языке и верни только JSON по переданной схеме.
</requirements>

<response_format>
Верни только JSON, соответствующий переданной JSON Schema, без пояснений и дополнительных полей. Структура: title (string), preconditions (array[string]), steps (array объектов с action (string) и expected (string)), expected_result (string). Все запрошенные проверки должны быть включены в steps.
</response_format>"""

client = AsyncOpenAI(
    base_url=OLLAMA_BASE_URL,
    api_key=os.getenv("OLLAMA_API_KEY", "ollama"),
)

class UTF8JSONResponse(JSONResponse):
    media_type = "application/json; charset=utf-8"

app = FastAPI(
    title="Mobile QA Agent API",
    description="Генерация структурированных тест-кейсов для мобильных приложений.",
    version="0.1.0",
    default_response_class=UTF8JSONResponse,
)


class GenerateRequest(BaseModel):
    task: str = Field(min_length=1, description="Тестовый сценарий на естественном языке")
    temperature: float = Field(default=0.2, ge=0, le=2)


class TestStep(BaseModel):
    action: str = Field(
        min_length=1,
        description="Одно действие из сценария или необходимый переход; без неподтверждённых деталей",
    )
    expected: str = Field(
        min_length=1,
        description="Непустой наблюдаемый результат; не выдумывай текст сообщения",
    )


class GeneratedTestCase(BaseModel):
    title: str = Field(
        min_length=1,
        description="Краткое название целевой проверки из сценария",
    )
    preconditions: list[str] = Field(
        description="Явно заданные предусловия; пустой массив, если их нет"
    )
    steps: list[TestStep] = Field(min_length=1)
    expected_result: str = Field(
        min_length=1,
        description="Итог, проверяемый в рамках сценария без дополнительных предположений",
    )


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/generate", response_model=GeneratedTestCase)
async def generate_test_case(request: GenerateRequest) -> GeneratedTestCase:
    schema = GeneratedTestCase.model_json_schema()
    try:
        completion = await client.chat.completions.create(
            model=OLLAMA_MODEL,
            temperature=request.temperature,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": json.dumps(
                        {"scenario": request.task},
                        ensure_ascii=False,
                    ),
                },
            ],
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "mobile_test_case",
                    "strict": True,
                    "schema": schema,
                },
            },
        )
    except APIError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Ошибка при обращении к Ollama: {exc.message}",
        ) from exc

    content = completion.choices[0].message.content
    if not content:
        raise HTTPException(status_code=502, detail="Ollama вернула пустой ответ")

    try:
        return GeneratedTestCase.model_validate(json.loads(content))
    except (json.JSONDecodeError, ValidationError) as exc:
        raise HTTPException(
            status_code=502,
            detail="Ollama вернула ответ, не соответствующий схеме тест-кейса",
        ) from exc
