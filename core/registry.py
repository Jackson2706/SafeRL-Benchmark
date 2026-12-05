from importlib import import_module
from typing import Generic, TypeVar

T = TypeVar("T")


class Registry(Generic[T]):
    def __init__(self, contract: type[T], entries: dict[str, str] | None = None):
        self.contract = contract
        self.entries = dict(entries or {})

    def register(self, name: str, entry: str) -> None:
        if name in self.entries:
            raise ValueError(f"Duplicate registration: {name}")
        self.entries[name] = entry

    def resolve(self, name: str) -> type[T]:
        if name not in self.entries:
            raise ValueError(
                f"Unknown {self.contract.__name__} {name!r}. Choices: {sorted(self.entries)}"
            )
        module, symbol = self.entries[name].split(":")
        implementation = getattr(import_module(module), symbol)
        if not isinstance(implementation, type) or not issubclass(implementation, self.contract):
            raise TypeError(f"{name!r} must implement {self.contract.__name__}")
        return implementation
