"""Tools the agent can call. Stage 1 ships a single trivial tool: get_time."""

from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel


class Tool:
    """A named callable the model can invoke with JSON arguments."""

    def __init__(
        self,
        name: str,
        description: str,
        args_model: type[BaseModel],
        func: Callable[..., str],
    ) -> None:
        self.name = name
        self.description = description
        self.args_model = args_model
        self.func = func

    @property
    def schema(self) -> dict[str, Any]:
        """OpenAI-style function-tool schema built from the pydantic args model."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.args_model.model_json_schema(),
            },
        }

    def run(self, **kwargs: Any) -> str:
        """Validate arguments against the args model, then execute the tool."""
        validated = self.args_model(**kwargs)
        return self.func(**validated.model_dump())


class GetTimeArgs(BaseModel):
    """No arguments; the tool returns the current UTC time."""


def _get_time() -> str:
    """Return the current UTC date and time as a human-readable string."""
    return datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")


get_time = Tool(
    name="get_time",
    description="Return the current date and time in UTC.",
    args_model=GetTimeArgs,
    func=_get_time,
)


def default_tools() -> dict[str, Tool]:
    """Return the registry of tools available to the agent."""
    return {get_time.name: get_time}
