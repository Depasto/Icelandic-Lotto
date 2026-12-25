"""Zakres liczb według dat pierwszych losowań, a nie maksimum zaobserwowanego w danych."""

import json
from pathlib import Path

import pandas as pd


DEFAULT_SCHEDULE = Path(__file__).with_suffix(".json")


def load_schedule(path=DEFAULT_SCHEDULE):
    schedule = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(schedule, list) or not schedule:
        raise ValueError("Harmonogram zakresów musi być niepustą listą.")
    previous = None
    for entry in schedule:
        date = pd.Timestamp(entry["first_draw"])
        if pd.isna(date) or (previous is not None and date <= previous):
            raise ValueError("Daty zakresów muszą być poprawne i ściśle rosnące.")
        if not isinstance(entry["maximum"], int) or entry["maximum"] < 5:
            raise ValueError("Zakres musi zawierać co najmniej pięć liczb.")
        if entry.get("precision", "day") not in ("day", "month"):
            raise ValueError("Dokładność daty musi wynosić day lub month.")
        previous = date
    return schedule


def maximum_on_date(date, schedule):
    date = pd.Timestamp(date).normalize()
    if pd.isna(date):
        raise ValueError("Niepoprawna data losowania.")
    selected = None
    for entry in schedule:
        start = pd.Timestamp(entry["first_draw"])
        if entry.get("precision", "day") == "month" and date.to_period("M") == start.to_period("M"):
            raise ValueError(f"Nieznany dokładny dzień zmiany zakresu w {start:%Y-%m}; uzupełnij harmonogram.")
        if start > date:
            break
        selected = entry["maximum"]
    if selected is None:
        raise ValueError(f"Brak znanego zakresu dla daty {date.date()}.")
    return selected
