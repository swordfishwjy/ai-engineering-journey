"""Seed the demo orders:  uv run python -m app.agent"""

from pathlib import Path

from app.config import get_settings

from .db import ORDERS, seed

path = Path(get_settings().orders_db)
seed(path)
print(f"seeded {len(ORDERS)} orders into {path}")
