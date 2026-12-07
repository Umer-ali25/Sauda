"""Product catalog: loading and fuzzy search."""

import json
import re
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel

from sauda.config import DATA_DIR

CATALOG_PATH = DATA_DIR / "catalog.json"

_STOPWORDS = {"a", "an", "the", "of", "for", "and", "some", "pack", "pcs", "with", "i", "want"}


class Product(BaseModel):
    id: str
    name: str
    brand: str
    category: str
    list_price: int
    target_price: int
    floor_price: int
    stock: int
    lead_time_days: int
    restock_days: int
    tags: list[str] = []

    @property
    def max_discount_pct(self) -> float:
        return round(100 * (1 - self.floor_price / self.list_price), 1)

    def public_view(self) -> dict:
        """What the customer-facing side may see (no target/floor prices)."""
        return {
            "product_id": self.id,
            "name": self.name,
            "brand": self.brand,
            "category": self.category,
            "price": self.list_price,
            "in_stock": self.stock > 0,
        }


def _normalize(token: str) -> str:
    token = token.lower()
    if len(token) > 4 and token.endswith("es") and not token.endswith("ses"):
        return token[:-2]
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def _tokens(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [_normalize(w) for w in words if w not in _STOPWORDS]


class Catalog:
    def __init__(self, products: list[Product], currency: str = "PKR"):
        self.products = products
        self.currency = currency
        self._by_id = {p.id.upper(): p for p in products}
        self._index = {
            p.id: set(_tokens(" ".join([p.name, p.brand, p.category, *p.tags]))) for p in products
        }

    @classmethod
    def load(cls, path: Path = CATALOG_PATH) -> "Catalog":
        raw = json.loads(path.read_text(encoding="utf-8"))
        return cls([Product(**p) for p in raw["products"]], currency=raw.get("currency", "PKR"))

    @property
    def categories(self) -> list[str]:
        return sorted({p.category for p in self.products})

    def get(self, product_id: str) -> Product | None:
        return self._by_id.get(str(product_id).strip().upper())

    def _score(self, product: Product, query_tokens: list[str]) -> float:
        haystack = self._index[product.id]
        score = 0.0
        for q in query_tokens:
            if q in haystack:
                score += 2.0
            elif len(q) >= 3 and any(q in h or h in q for h in haystack if len(h) >= 3):
                score += 1.0
            elif any(SequenceMatcher(None, q, h).ratio() >= 0.8 for h in haystack):
                score += 0.8  # typo tolerance ("shampo", "detergant")
        return score

    def search(
        self,
        query: str = "",
        category: str | None = None,
        max_price: float | None = None,
        limit: int = 5,
    ) -> list[Product]:
        candidates = self.products
        if category:
            cat = category.strip().lower()
            candidates = [p for p in candidates if cat in p.category.lower()]
        if max_price is not None:
            candidates = [p for p in candidates if p.list_price <= max_price]

        query_tokens = _tokens(query or "")
        if not query_tokens:
            # Browsing a category or price range: return in a stable order.
            return sorted(candidates, key=lambda p: p.list_price)[:limit] if category else []

        scored = [(self._score(p, query_tokens), p) for p in candidates]
        scored = [(s, p) for s, p in scored if s > 0]
        scored.sort(key=lambda sp: (-sp[0], sp[1].list_price))
        return [p for _, p in scored[:limit]]


@lru_cache
def get_catalog() -> Catalog:
    return Catalog.load()
