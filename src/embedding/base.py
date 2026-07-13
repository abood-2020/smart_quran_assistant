from abc import ABC, abstractmethod


class EmbeddingClient(ABC):
    dimension: int

    @abstractmethod
    async def embed_texts(self, texts: list[str]) -> list[list[float]]: ...

    async def embed_text(self, text: str) -> list[float]:
        return (await self.embed_texts([text]))[0]
