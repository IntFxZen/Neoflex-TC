import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from app.main import app, client
from app.retriever import BM25Retriever, DocumentChunk, load_knowledge_chunks


def test_generate_returns_validated_test_case(monkeypatch, tmp_path):
    generated = {
        "scenario_summary": "Авторизованный пользователь оформляет заказ",
        "requirements": ["Оформить заказ"],
        "title": "Проверка оформления заказа",
        "preconditions": ["Пользователь авторизован"],
        "steps": [
            {
                "action": "Добавить товар в корзину и оформить заказ",
                "expected": "Открыта форма оплаты",
            }
        ],
        "requirement_coverage": [
            {"requirement": "Оформить заказ", "step_numbers": [1]}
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
    monkeypatch.setattr("app.main.KNOWLEDGE_DIR", tmp_path)

    response = TestClient(app).post(
        "/generate",
        json={"task": "Оформи заказ", "temperature": 0.7},
    )

    assert response.status_code == 200
    assert response.json() == generated
    assert create.await_args.kwargs["temperature"] == 0.7
    assert create.await_args.kwargs["model"] == "qwen2.5:7b"
    assert create.await_args.kwargs["response_format"]["type"] == "json_schema"
    response_schema = create.await_args.kwargs["response_format"]["json_schema"]["schema"]
    assert "requirement_coverage" in response_schema["properties"]
    assert response_schema["additionalProperties"] is False
    assert all(
        definition["additionalProperties"] is False
        for definition in response_schema["$defs"].values()
    )
    system_prompt = create.await_args.kwargs["messages"][0]["content"]
    assert all(
        f"<{section}>" in system_prompt and f"</{section}>" in system_prompt
        for section in ("role", "task", "context", "requirements", "response_format")
    )
    assert "извлеки все явно заданные условия" in system_prompt
    assert "Не выдумывай" in system_prompt
    assert "каждому requirement соответствует ровно одна запись" in system_prompt
    user_message = json.loads(create.await_args.kwargs["messages"][1]["content"])
    assert user_message == {"scenario": "Оформи заказ", "retrieved_context": []}


def test_bm25_retrieves_relevant_documents_in_rank_order():
    retriever = BM25Retriever(
        [
            DocumentChunk("Оплата заказа картой", "payment.md"),
            DocumentChunk("Настройка профиля пользователя", "profile.md"),
            DocumentChunk("Ошибка оплаты картой при потере сети", "network.md"),
        ]
    )

    results = retriever.retrieve("ошибка оплаты картой", top_k=2)

    assert [result.document.source for result in results] == [
        "network.md",
        "payment.md",
    ]
    assert results[0].score > results[1].score


def test_bm25_returns_no_matches_for_unrelated_query():
    retriever = BM25Retriever([DocumentChunk("Настройка профиля", "profile.md")])

    assert retriever.retrieve("оплата заказа") == []


def test_load_knowledge_chunks_reads_text_and_markdown(tmp_path):
    (tmp_path / "requirements.md").write_text(
        "# Оплата\n\nПокупка подтверждается после оплаты.", encoding="utf-8"
    )
    (tmp_path / "notes.txt").write_text("Ошибка сети при оплате.", encoding="utf-8")
    (tmp_path / "ignored.json").write_text("не индексировать", encoding="utf-8")

    chunks = load_knowledge_chunks(tmp_path)

    assert [(chunk.source, chunk.text) for chunk in chunks] == [
        ("notes.txt", "Ошибка сети при оплате."),
        ("requirements.md", "# Оплата\n\nПокупка подтверждается после оплаты."),
    ]


def test_generate_includes_retrieved_context(monkeypatch, tmp_path):
    (tmp_path / "payment.md").write_text(
        "При потере сети во время оплаты заказ не подтверждается.", encoding="utf-8"
    )
    monkeypatch.setattr("app.main.KNOWLEDGE_DIR", tmp_path)
    generated = {
        "scenario_summary": "Проверка оплаты при потере сети",
        "requirements": ["Заказ не подтверждается при потере сети"],
        "title": "Потеря сети во время оплаты",
        "preconditions": [],
        "steps": [
            {
                "action": "Начать оплату и отключить сеть",
                "expected": "Заказ не подтверждён",
            }
        ],
        "requirement_coverage": [
            {
                "requirement": "Заказ не подтверждается при потере сети",
                "step_numbers": [1],
            }
        ],
        "expected_result": "Заказ не подтверждён",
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
        json={"task": "Проверь оплату при потере сети"},
    )

    assert response.status_code == 200
    user_message = json.loads(create.await_args.kwargs["messages"][1]["content"])
    assert user_message == {
        "scenario": "Проверь оплату при потере сети",
        "retrieved_context": [
            {
                "source": "payment.md",
                "text": "При потере сети во время оплаты заказ не подтверждается.",
            }
        ],
    }


def test_generate_reports_knowledge_read_errors(monkeypatch, tmp_path):
    knowledge_file = tmp_path / "not-a-directory"
    knowledge_file.write_text("invalid corpus path", encoding="utf-8")
    monkeypatch.setattr("app.main.KNOWLEDGE_DIR", knowledge_file)
    create = AsyncMock()
    monkeypatch.setattr(client.chat.completions, "create", create)

    response = TestClient(app).post("/generate", json={"task": "Проверь оплату"})

    assert response.status_code == 500
    assert "Не удалось прочитать базу знаний" in response.json()["detail"]
    create.assert_not_awaited()


def test_generate_rejects_temperature_out_of_range():
    response = TestClient(app).post(
        "/generate",
        json={"task": "Оформи заказ", "temperature": 2.1},
    )

    assert response.status_code == 422


def test_bm25_rejects_invalid_top_k():
    retriever = BM25Retriever([])

    with pytest.raises(ValueError, match="top_k must be greater than zero"):
        retriever.retrieve("оплата", top_k=0)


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


def test_generate_rejects_empty_provider_choices(monkeypatch):
    create = AsyncMock(return_value=SimpleNamespace(choices=[]))
    monkeypatch.setattr(client.chat.completions, "create", create)

    response = TestClient(app).post("/generate", json={"task": "Оформи заказ"})

    assert response.status_code == 502
    assert response.json()["detail"] == "Ollama вернула пустой ответ"


def test_generate_rejects_empty_step_result(monkeypatch):
    generated = {
        "scenario_summary": "Пользователь входит в приложение",
        "requirements": ["Проверить вход"],
        "title": "Проверка входа",
        "preconditions": [],
        "steps": [{"action": "Нажать кнопку входа", "expected": ""}],
        "requirement_coverage": [
            {"requirement": "Проверить вход", "step_numbers": [1]}
        ],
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


def test_generate_rejects_requirement_coverage_with_unknown_step(monkeypatch):
    generated = {
        "scenario_summary": "Пользователь оформляет заказ",
        "requirements": ["Оформить заказ"],
        "title": "Оформление заказа",
        "preconditions": [],
        "steps": [{"action": "Открыть корзину", "expected": "Показана корзина"}],
        "requirement_coverage": [
            {"requirement": "Оформить заказ", "step_numbers": [2]}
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

    response = TestClient(app).post("/generate", json={"task": "Оформи заказ"})

    assert response.status_code == 502
    assert "не соответствующий схеме" in response.json()["detail"]
