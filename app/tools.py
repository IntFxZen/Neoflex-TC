import json
import re
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from app.retriever import BM25Retriever, DocumentChunk, SearchResult, load_knowledge_chunks


class ToolInput(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RetrievedChunk(BaseModel):
    source: str
    text: str
    score: float


class SearchKnowledgeInput(ToolInput):
    query: str = Field(min_length=1, max_length=1000)


class SearchKnowledgeOutput(BaseModel):
    results: list[RetrievedChunk]


class ReadScreenInput(ToolInput):
    pass


class UIElement(BaseModel):
    id: str
    label: str
    enabled: bool


class ReadScreenOutput(BaseModel):
    screen: str
    elements: list[UIElement]
    network_connected: bool


class PerformUIActionInput(ToolInput):
    action: Literal[
        "open_catalog",
        "select_product",
        "add_to_cart",
        "open_cart",
        "enter_promo",
        "apply_promo",
        "checkout",
        "open_payment",
        "submit_payment",
        "retry_payment",
        "remove_product",
    ]
    value: str = Field(
        default="",
        description="Значение для поля/действия; пустая строка, если не нужно",
    )


class PerformUIActionOutput(BaseModel):
    screen: str
    message: str
    action_succeeded: bool
    cart_items: int
    order_created: bool
    order_count: int


class SetNetworkInput(ToolInput):
    connected: bool


class SetNetworkOutput(BaseModel):
    network_connected: bool
    scope: Literal["simulated_test_environment"] = "simulated_test_environment"


class ReadLogsInput(ToolInput):
    limit: int = Field(ge=1, le=100)


class ReadLogsOutput(BaseModel):
    entries: list[str]


class PrepareBugReportInput(ToolInput):
    title: str = Field(min_length=1, max_length=200)
    description: str = Field(min_length=1, max_length=2000)
    reproduction_steps: list[str] = Field(min_length=1, max_length=30)


class PrepareBugReportOutput(BaseModel):
    draft_id: str
    title: str
    description: str
    reproduction_steps: list[str]
    posted: Literal[False] = False
    approval_required: Literal[True] = True


@dataclass(frozen=True)
class ToolDefinition:
    name: str
    description: str
    input_model: type[ToolInput]

    def as_openai_tool(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.input_model.model_json_schema(),
                "strict": True,
            },
        }


TOOL_DEFINITIONS = (
    ToolDefinition(
        "search_knowledge",
        "Найти подтверждённые требования и спецификации по текущему сценарию.",
        SearchKnowledgeInput,
    ),
    ToolDefinition(
        "read_screen",
        "Прочитать Accessibility Tree текущего экрана из изолированного Android-симулятора.",
        ReadScreenInput,
    ),
    ToolDefinition(
        "perform_ui_action",
        "Выполнить действие в симуляторе. Передавай только action и value; если значение не нужно, value можно опустить или передать пустой строкой.",
        PerformUIActionInput,
    ),
    ToolDefinition(
        "set_network",
        "Включить или отключить сеть только в изолированной тестовой симуляции.",
        SetNetworkInput,
    ),
    ToolDefinition(
        "read_logs",
        "Прочитать последние диагностические записи тестовой симуляции.",
        ReadLogsInput,
    ),
    ToolDefinition(
        "prepare_bug_report",
        "Подготовить черновик дефекта. Инструмент не публикует тикет; публикация требует отдельного подтверждения QA.",
        PrepareBugReportInput,
    ),
)

_ELEMENTS_BY_SCREEN: dict[str, list[UIElement]] = {
    "home": [
        UIElement(id="open_catalog", label="Открыть каталог", enabled=True),
        UIElement(id="open_cart", label="Открыть корзину", enabled=True),
    ],
    "catalog": [
        UIElement(id="select_product", label="Выбрать тестовый товар", enabled=True),
        UIElement(id="open_cart", label="Открыть корзину", enabled=True),
    ],
    "product": [
        UIElement(id="add_to_cart", label="Добавить тестовый товар в корзину", enabled=True),
    ],
    "cart": [
        UIElement(id="enter_promo", label="Ввести промокод", enabled=True),
        UIElement(id="apply_promo", label="Применить промокод", enabled=True),
        UIElement(id="remove_product", label="Удалить товар", enabled=True),
        UIElement(id="checkout", label="Оформить заказ", enabled=True),
    ],
    "checkout": [
        UIElement(id="open_payment", label="Перейти к оплате", enabled=True),
    ],
    "payment": [
        UIElement(id="submit_payment", label="Оплатить", enabled=True),
        UIElement(id="retry_payment", label="Повторить оплату", enabled=True),
    ],
    "error": [
        UIElement(id="retry_payment", label="Повторить оплату", enabled=True),
        UIElement(id="open_cart", label="Вернуться в корзину", enabled=True),
    ],
    "success": [
        UIElement(id="open_cart", label="Вернуться в корзину", enabled=True),
    ],
}


class SimulatedAndroidEnvironment:
    """Isolated deterministic adapter; it never controls a physical device."""

    def __init__(self) -> None:
        self.screen = "home"
        self.network_connected = True
        self.cart_items = 0
        self.promo_code = ""
        self.promo_applied = False
        self.order_created = False
        self.order_count = 0
        self.logs: list[str] = []
        self.bug_drafts: list[PrepareBugReportOutput] = []

    def read_screen(self) -> ReadScreenOutput:
        elements = _ELEMENTS_BY_SCREEN.get(self.screen, [])
        if self.screen == "cart":
            elements = [
                element.model_copy(
                    update={"enabled": self.cart_items > 0}
                    if element.id in {"remove_product", "checkout"}
                    else {}
                )
                for element in elements
            ]
        return ReadScreenOutput(
            screen=self.screen,
            elements=elements,
            network_connected=self.network_connected,
        )

    def perform_ui_action(self, request: PerformUIActionInput) -> PerformUIActionOutput:
        action = request.action
        message = ""
        action_succeeded = False

        if action == "open_catalog" and self.screen == "home":
            self.screen = "catalog"
            message = "Открыт каталог тестового приложения."
            action_succeeded = True
        elif action == "select_product" and self.screen == "catalog":
            self.screen = "product"
            message = "Выбран тестовый товар."
            action_succeeded = True
        elif action == "add_to_cart" and self.screen in {"catalog", "product"}:
            self.cart_items += 1
            self.screen = "cart"
            message = "Тестовый товар добавлен в корзину."
            action_succeeded = True
        elif action == "open_cart":
            self.screen = "cart"
            message = "Открыта корзина."
            action_succeeded = True
        elif action == "enter_promo" and self.screen == "cart":
            self.promo_code = request.value.strip()
            message = "Код введён в тестовую форму."
            action_succeeded = True
        elif action == "apply_promo" and self.screen == "cart":
            self.promo_applied = self.promo_code.casefold() == "save10"
            message = (
                "Тестовый промокод применён."
                if self.promo_applied
                else "Тестовый промокод отклонён."
            )
            action_succeeded = True
        elif action == "remove_product" and self.screen == "cart":
            self.cart_items = 0
            message = "Корзина очищена."
            action_succeeded = True
        elif action == "checkout" and self.screen == "cart":
            if self.cart_items:
                self.screen = "checkout"
                message = "Открыто оформление тестового заказа."
            else:
                self.screen = "error"
                message = "Нельзя оформить пустую корзину."
            action_succeeded = True
        elif action == "open_payment" and self.screen == "checkout":
            self.screen = "payment"
            message = "Открыт экран тестовой оплаты."
            action_succeeded = True
        elif action in {"submit_payment", "retry_payment"} and self.screen in {
            "payment",
            "error",
        }:
            if self.order_created:
                message = "Повтор не создал новый заказ."
                self.screen = "success"
            elif not self.network_connected:
                self.screen = "error"
                message = "Оплата остановлена: сеть недоступна."
                self.logs.append("payment_error: network unavailable")
            else:
                self.order_created = True
                self.order_count = 1
                self.screen = "success"
                message = "Тестовый заказ создан."
            action_succeeded = True
        else:
            message = f"Действие {action} недоступно на экране {self.screen}."

        self.logs.append(f"ui_action: {action}; screen={self.screen}")
        return PerformUIActionOutput(
            screen=self.screen,
            message=message,
            action_succeeded=action_succeeded,
            cart_items=self.cart_items,
            order_created=self.order_created,
            order_count=self.order_count,
        )

    def set_network(self, request: SetNetworkInput) -> SetNetworkOutput:
        self.network_connected = request.connected
        self.logs.append(f"network: {'connected' if request.connected else 'disconnected'}")
        return SetNetworkOutput(network_connected=self.network_connected)

    def read_logs(self, request: ReadLogsInput) -> ReadLogsOutput:
        return ReadLogsOutput(
            entries=[
                redact_secrets(entry)
                for entry in self.logs[-request.limit :]
            ]
        )


class ToolRuntime:
    def __init__(self, knowledge_dir: Path) -> None:
        self.environment = SimulatedAndroidEnvironment()
        documents = load_knowledge_chunks(knowledge_dir)
        self.retriever = BM25Retriever(documents)
        self.definitions = {item.name: item for item in TOOL_DEFINITIONS}

    def invoke(self, name: str, arguments_json: str) -> dict[str, Any]:
        definition = self.definitions.get(name)
        if definition is None:
            raise ValueError(f"Unknown tool: {name}")
        request = definition.input_model.model_validate_json(arguments_json)
        if isinstance(request, SearchKnowledgeInput):
            output = SearchKnowledgeOutput(
                results=[
                    RetrievedChunk(
                        source=result.document.source,
                        text=result.document.text,
                        score=result.score,
                    )
                    for result in self.retriever.retrieve(request.query, top_k=5)
                ]
            )
        elif isinstance(request, ReadScreenInput):
            output = self.environment.read_screen()
        elif isinstance(request, PerformUIActionInput):
            output = self.environment.perform_ui_action(request)
        elif isinstance(request, SetNetworkInput):
            if self.environment.screen not in {"payment", "error"}:
                raise ValueError(
                    "Network changes are allowed only on payment or error screens"
                )
            output = self.environment.set_network(request)
        elif isinstance(request, ReadLogsInput):
            output = self.environment.read_logs(request)
        elif isinstance(request, PrepareBugReportInput):
            output = PrepareBugReportOutput(
                draft_id=str(uuid.uuid4()),
                title=request.title,
                description=request.description,
                reproduction_steps=request.reproduction_steps,
            )
            self.environment.bug_drafts.append(output)
        else:
            raise ValueError(f"No implementation registered for tool: {name}")
        return output.model_dump(mode="json")


def parse_tool_arguments(arguments: str) -> dict[str, Any]:
    parsed = json.loads(arguments)
    if not isinstance(parsed, dict):
        raise ValueError("Tool arguments must be a JSON object")
    return parsed


def redact_secrets(text: str) -> str:
    return re.sub(
        r"(?i)\b(password|token|secret)\s*[:=]\s*\S+",
        r"\1=[REDACTED]",
        text,
    )
