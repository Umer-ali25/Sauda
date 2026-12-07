"""Build data/catalog.json from a compact product table.

Pricing rules live here so they are easy to audit:
  floor_price  = list_price * (1 - max_discount)        (hard minimum, never crossed)
  target_price = list_price * (1 - 0.4 * max_discount)  (what the seller hopes to get)

Run: uv run python scripts/build_catalog.py
"""

import json
import math
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "data" / "catalog.json"

# category: (id prefix, max discount, delivery lead days, restock days)
CATEGORIES = {
    "Groceries": ("GRO", 0.08, 1, 2),
    "Beverages": ("BEV", 0.10, 1, 3),
    "Snacks": ("SNK", 0.12, 1, 3),
    "Personal Care": ("PER", 0.15, 2, 4),
    "Household": ("HOU", 0.15, 2, 4),
    "Electronics": ("ELE", 0.20, 3, 7),
}

# (category, name, brand, list_price PKR, stock, tags, lead-days override)
# fmt: off
PRODUCTS = [
    ("Groceries", "Super Kernel Basmati Rice 5kg", "Guard", 2350, 80, ["rice", "chawal"], None),
    ("Groceries", "Sella Basmati Rice 10kg", "Falak", 4500, 40, ["rice", "chawal"], None),
    ("Groceries", "Chakki Atta 10kg", "Sunridge", 1450, 120, ["flour", "atta", "wheat"], None),
    ("Groceries", "Cooking Oil 5L", "Dalda", 2950, 60, ["oil", "ghee"], None),
    ("Groceries", "Sunflower Oil 3L", "Habib", 1850, 45, ["oil"], None),
    ("Groceries", "White Sugar 5kg", "Store Brand", 780, 150, ["sugar", "cheeni"], None),
    ("Groceries", "Red Lentils (Masoor Daal) 1kg", "Store Brand", 420, 90, ["daal", "lentils"], None),
    ("Groceries", "White Chickpeas (Kabuli Chana) 1kg", "Store Brand", 480, 70, ["chana"], None),
    ("Groceries", "Iodized Salt 800g", "National", 70, 200, ["salt", "namak"], None),
    ("Groceries", "Farm Eggs (Dozen)", "Farm Fresh", 450, 60, ["eggs", "anday"], None),
    ("Groceries", "Fresh Milk 1L", "Olpers", 290, 200, ["milk", "doodh"], None),
    ("Groceries", "Salted Butter 200g", "Nurpur", 650, 50, ["butter", "makhan"], None),
    ("Groceries", "Cheddar Cheese Slices 200g", "Adams", 720, 30, ["cheese"], None),
    ("Groceries", "Plain Yogurt 1kg", "Nestle", 380, 80, ["yogurt", "dahi"], None),
    ("Groceries", "Whole Wheat Bread", "Dawn", 220, 40, ["bread"], None),
    ("Beverages", "Danedar Black Tea 950g", "Tapal", 2100, 70, ["tea", "chai"], None),
    ("Beverages", "Green Tea (30 bags)", "Lipton", 450, 60, ["tea"], None),
    ("Beverages", "Classic Instant Coffee 200g", "Nescafe", 2400, 25, ["coffee"], None),
    ("Beverages", "Cola 1.5L", "Pepsi", 200, 150, ["soft drink", "cold drink", "soda"], None),
    ("Beverages", "Mineral Water 1.5L (Pack of 6)", "Nestle Pure Life", 600, 100, ["water"], None),
    ("Beverages", "Mango Juice 1L", "Fruita Vitals", 380, 80, ["juice"], None),
    ("Beverages", "Energy Drink 250ml", "Sting", 120, 200, ["energy"], None),
    ("Beverages", "Rose Syrup 800ml", "Rooh Afza", 450, 60, ["sharbat", "syrup"], None),
    ("Beverages", "Powdered Milk 900g", "Nido", 2600, 35, ["milk powder"], None),
    ("Snacks", "Potato Chips Family Pack", "Lays", 200, 120, ["chips", "crisps"], None),
    ("Snacks", "Dairy Milk Chocolate 100g", "Cadbury", 450, 90, ["chocolate"], None),
    ("Snacks", "Sooper Cream Biscuits Family Pack", "Peek Freans", 180, 150, ["biscuits"], None),
    ("Snacks", "Mixed Nimko 500g", "Kolson", 650, 40, ["nimko", "namkeen"], None),
    ("Snacks", "Salted Peanuts 400g", "Store Brand", 550, 50, ["peanuts", "nuts"], None),
    ("Snacks", "Instant Noodles (Pack of 5)", "Knorr", 400, 100, ["noodles"], None),
    ("Snacks", "Corn Flakes 500g", "Kellogg's", 1150, 40, ["cereal"], None),
    ("Snacks", "Almonds 500g", "Store Brand", 2400, 25, ["badam", "nuts", "dry fruit"], None),
    ("Snacks", "Strawberry Jam 450g", "Mitchell's", 650, 45, ["jam"], None),
    ("Personal Care", "Anti-Dandruff Shampoo 360ml", "Head & Shoulders", 1250, 60, ["shampoo"], None),
    ("Personal Care", "Beauty Soap (Pack of 4)", "Lux", 600, 100, ["soap"], None),
    ("Personal Care", "Toothpaste 150g", "Colgate", 450, 90, ["toothpaste"], None),
    ("Personal Care", "Toothbrush (Pack of 3)", "Oral-B", 550, 70, ["toothbrush"], None),
    ("Personal Care", "Body Lotion 400ml", "Nivea", 1450, 40, ["lotion", "moisturizer"], None),
    ("Personal Care", "Hand Wash Refill 450ml", "Dettol", 520, 60, ["handwash"], None),
    ("Personal Care", "Shaving Gel 200ml", "Gillette", 900, 30, ["shaving"], None),
    ("Personal Care", "Sanitary Pads (Pack of 16)", "Always", 650, 50, ["pads"], None),
    ("Personal Care", "Deodorant Spray 150ml", "Rexona", 850, 45, ["deodorant", "body spray"], None),
    ("Personal Care", "Baby Diapers Size 4 (Pack of 52)", "Pampers", 4200, 20, ["diapers"], None),
    ("Household", "Laundry Detergent 2kg", "Surf Excel", 1350, 70, ["detergent", "washing powder"], None),
    ("Household", "Dishwashing Liquid 750ml", "Lemon Max", 450, 90, ["dishwash"], None),
    ("Household", "Floor Cleaner 1L", "Dettol", 750, 50, ["cleaner"], None),
    ("Household", "Toilet Cleaner 500ml", "Harpic", 420, 60, ["cleaner"], None),
    ("Household", "Tissue Box (Pack of 3)", "Rose Petal", 650, 80, ["tissue"], None),
    ("Household", "Toilet Rolls (Pack of 12)", "Rose Petal", 1300, 40, ["toilet paper"], None),
    ("Household", "Large Garbage Bags (30 pcs)", "Store Brand", 350, 100, ["trash bags"], None),
    ("Household", "Insect Killer Spray 450ml", "Mortein", 800, 35, ["insect", "mosquito"], None),
    ("Household", "Aluminium Foil 25ft", "Hotpack", 450, 50, ["foil"], None),
    ("Electronics", "LED Bulb 12W (Pack of 2)", "Philips", 900, 80, ["bulb", "light"], 2),
    ("Electronics", "Electric Kettle 1.7L", "Anex", 5500, 15, ["kettle"], None),
    ("Electronics", "Steam Iron", "Philips", 8500, 12, ["iron"], None),
    ("Electronics", "Hand Blender", "Westpoint", 7200, 10, ["blender"], None),
    ("Electronics", "2-Slice Toaster", "Anex", 6500, 8, ["toaster"], None),
    ("Electronics", "Rechargeable Fan 16-inch", "Sogo", 18500, 6, ["fan"], 4),
    ("Electronics", "Power Bank 10000mAh", "Anker", 7500, 20, ["power bank", "charger"], None),
    ("Electronics", "6-Way Extension Board", "Schneider", 1800, 40, ["extension"], None),
    ("Electronics", "AA Batteries (Pack of 4)", "Energizer", 650, 100, ["batteries", "cells"], 2),
    ("Electronics", "Bluetooth Earbuds", "Audionic", 4500, 18, ["earbuds", "headphones"], None),
    ("Electronics", "Microwave Oven 20L", "Dawlance", 32000, 5, ["microwave"], 5),
    ("Electronics", "Air Fryer 4L", "Anex", 22000, 7, ["air fryer"], 4),
]
# fmt: on


def _round_price(value: float, list_price: int, down: bool) -> int:
    """Round to a friendly price: nearest 5 for prices of Rs 500+, whole rupees below."""
    step = 5 if list_price >= 500 else 1
    rounder = math.floor if down else round
    return int(rounder(value / step) * step)


def build() -> list[dict]:
    counters: dict[str, int] = {}
    products = []
    for category, name, brand, list_price, stock, tags, lead_override in PRODUCTS:
        prefix, max_discount, lead_days, restock_days = CATEGORIES[category]
        counters[prefix] = counters.get(prefix, 0) + 1
        floor_price = _round_price(list_price * (1 - max_discount), list_price, down=True)
        target_price = _round_price(list_price * (1 - 0.4 * max_discount), list_price, down=False)
        assert floor_price < target_price < list_price, name
        products.append(
            {
                "id": f"{prefix}-{counters[prefix]:03d}",
                "name": name,
                "brand": brand,
                "category": category,
                "list_price": list_price,
                "target_price": target_price,
                "floor_price": floor_price,
                "stock": stock,
                "lead_time_days": lead_override or lead_days,
                "restock_days": restock_days,
                "tags": tags,
            }
        )
    return products


if __name__ == "__main__":
    catalog = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"currency": "PKR", "products": catalog}, indent=2), encoding="utf-8")
    print(f"Wrote {len(catalog)} products to {OUT}")
