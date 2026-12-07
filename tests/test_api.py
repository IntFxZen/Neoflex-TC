import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

from fastapi.testclient import TestClient

from app.main import app, client


def test_generate_returns_validated_test_case(monkeypatch):
    generated = {
        "title": "Проверка оформления заказа",
        "preconditions": ["Пользователь авторизован"],
        "steps": [
            {
                "action": "Добавить товар в корзину и оформить заказ",
                "expected": "Открыта форма оплаты",
            }
        ],
        "expected_result": "Заказ оформлен",
    }
    create = AsyncMock(
        return_value=SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=json.dumps(generated))
                )
            ]
        )
    )
    monkeypatch.setattr(client.chat.completions, "create", create)

    response = TestClient(app).post(
        "/generate",
        json={"task": "Оформи заказ", "temperature": 0.7},
    )

    assert response.status_code == 200
    assert response.json() == generated
    assert create.await_args.kwargs["temperature"] == 0.7
    assert create.await_args.kwargs["model"] == "qwen2.5:7b"
    assert create.await_args.kwargs["response_format"]["type"] == "json_schema"
    system_prompt = create.await_args.kwargs["messages"][0]["content"]
    assert all(
        f"<{section}>" in system_prompt and f"</{section}>" in system_prompt
        for section in ("role", "task", "context", "requirements", "response_format")
    )
    assert "Декомпозируй сценарий" in system_prompt
    assert "Не выдумывай" in system_prompt
    user_message = json.loads(create.await_args.kwargs["messages"][1]["content"])
    assert user_message == {"scenario": "Оформи заказ"}


def test_generate_rejects_temperature_out_of_range():
    response = TestClient(app).post(
        "/generate",
        json={"task": "Оформи заказ", "temperature": 2.1},
    )

    assert response.status_code == 422


def test_generate_rejects_response_that_does_not_match_schema(monkeypatch):
    create = AsyncMock(
        return_value=SimpleNamespace(
            choices=[
                SimpleNamespace(message=SimpleNamespace(content='{"title":"Missing fields"}'))
            ]
        )
    )
    monkeypatch.setattr(client.chat.completions, "create", create)

    response = TestClient(app).post("/generate", json={"task": "Оформи заказ"})

    assert response.status_code == 502
    assert "не соответствующий схеме" in response.json()["detail"]


def test_generate_rejects_empty_step_result(monkeypatch):
    generated = {
        "title": "Проверка входа",
        "preconditions": [],
        "steps": [{"action": "Нажать кнопку входа", "expected": ""}],
        "expected_result": "Появляется сообщение об ошибке",
    }
    create = AsyncMock(
        return_value=SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=json.dumps(generated))
                )
            ]
        )
    )
    monkeypatch.setattr(client.chat.completions, "create", create)

    response = TestClient(app).post("/generate", json={"task": "Проверь вход"})

    assert response.status_code == 502
    assert "не соответствующий схеме" in response.json()["detail"]
