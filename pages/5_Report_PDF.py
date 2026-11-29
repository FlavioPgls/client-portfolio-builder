"""Streamlit page: client PDF report (implemented in phase 5)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


from cpb import ui

ui.page_header("Report PDF", "Report per il cliente: disponibile a breve.")
