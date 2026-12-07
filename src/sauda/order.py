"""Order state: the single source of truth for what the customer is buying."""

import hashlib
import json
from datetime import date

from pydantic import BaseModel, Field


class OrderItem(BaseModel):
    product_id: str
    name: str
    quantity: int = Field(gt=0)
    list_price: int
    unit_price: int  # current agreed / offered price per unit

    @property
    def line_total(self) -> int:
        return self.quantity * self.unit_price

    @property
    def discount_pct(self) -> float:
        return round(100 * (1 - self.unit_price / self.list_price), 1)


class Order(BaseModel):
    items: list[OrderItem] = []
    delivery_date: date | None = None

    def find(self, product_id: str) -> OrderItem | None:
        return next((i for i in self.items if i.product_id == product_id), None)

    @property
    def total(self) -> int:
        return sum(i.line_total for i in self.items)

    @property
    def list_total(self) -> int:
        return sum(i.quantity * i.list_price for i in self.items)

    @property
    def discount(self) -> int:
        return self.list_total - self.total

    @property
    def is_empty(self) -> bool:
        return not self.items

    def fingerprint(self) -> str:
        """Stable hash of the order contents, used to detect changes after a summary."""
        payload = json.dumps(self.model_dump(mode="json"), sort_keys=True)
        return hashlib.sha256(payload.encode()).hexdigest()[:16]

    def view(self) -> dict:
        """Compact JSON view shared with the model and shown in the UI."""
        return {
            "items": [
                {
                    "product_id": i.product_id,
                    "name": i.name,
                    "quantity": i.quantity,
                    "list_price": i.list_price,
                    "unit_price": i.unit_price,
                    "line_total": i.line_total,
                }
                for i in self.items
            ],
            "delivery_date": self.delivery_date.isoformat() if self.delivery_date else None,
            "total": self.total,
            "discount": self.discount,
        }
