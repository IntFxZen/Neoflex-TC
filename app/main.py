import json
import os

from fastapi import FastAPI, HTTPException
from openai import APIError, AsyncOpenAI
from pydantic import BaseModel, Field, ValidationError
from fastapi.responses import JSONResponse


OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")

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
    action: str
    expected: str


class GeneratedTestCase(BaseModel):
    title: str
    preconditions: list[str]
    steps: list[TestStep] = Field(min_length=1)
    expected_result: str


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
                {
                    "role": "system",
                    "content": (
                        "Ты опытный QA-инженер мобильных приложений. Составь тест-кейс "
                        "строго по сценарию пользователя. Все текстовые значения ответа "
                        "пиши на русском языке. Сохраняй каждое указанное пользователем "
                        "условие и действие; не подменяй запрос общим тестом приложения "
                        "и не добавляй несвязанные проверки. Не выдумывай конкретные "
                        "данные, которых нет в запросе. Разбей сценарий на короткие "
                        "последовательные шаги и укажи наблюдаемый ожидаемый результат "
                        "для каждого шага. Верни только JSON по заданной JSON Schema, "
                        "без полей вне схемы."
                    ),
                },
                {"role": "user", "content": request.task},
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
