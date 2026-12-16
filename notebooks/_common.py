"""Общие вспомогательные средства для русскоязычного отчёта в notebooks/.

Модуль содержит только презентационную обвязку: пути репозитория, загрузку
разбиений через production-модуль, стиль графиков с кириллицей и печать
диалогов. Логика пайплайна остаётся в корневых модулях репозитория.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DATA_DIR = REPO_ROOT / "data"
SCORES_DIR = REPO_ROOT / "scores"
ARTIFACTS_DIR = REPO_ROOT / "artifacts" / "tiny2-role-29"

# Детерминированные диалоги-иллюстрации: все размеченные примеры взяты из train,
# а примеры предсказания — из test (без target).
SHOWCASE = {
    "multi_candidate": "37123966968",
    "position_composite": "89593606274",
    "trap_services": "90504259770",
    "offer_frame": "40726333485",
    "surface_reconciliation": "54763654077",
    "placeholder_noise": "71228387481",
    "bert_flip": "85461370048",
    "bert_context": "18035058722",
    "pipeline_dialog": "14042841431",
    "test_slice": [
        "37854084096",
        "24458979939",
        "90726525373",
        "14042841431",
        "14698892656",
    ],
}

VERTICALS = ("Goods", "Transport", "Realty", "Services")
VERTICALS_RU = {
    "Goods": "Товары",
    "Transport": "Транспорт",
    "Realty": "Недвижимость",
    "Services": "Услуги",
}


def configure_plot_style():
    """Включить шрифт DejaVu Sans, который корректно отображает кириллицу."""
    import matplotlib

    matplotlib.rcParams.update({
        "font.family": "DejaVu Sans",
        "figure.dpi": 110,
        "axes.unicode_minus": False,
    })
    return matplotlib


def load_split(name: str):
    """Загрузить train/val/test через production-загрузчик candidate_recall."""
    import candidate_recall as cr

    return cr.load_split(name)


def require_file(path, hint: str = ""):
    """Понятно остановиться, если gitignored-артефакт отсутствует."""
    p = Path(path)
    if not p.exists():
        message = f"Не найден обязательный файл: {p}"
        if hint:
            message += f"\nКоманда для восстановления: {hint}"
        raise FileNotFoundError(message)
    return p


def vertical_ru(vertical: str) -> str:
    return VERTICALS_RU.get(str(vertical), str(vertical))


def show_dialog(
    chat_id,
    split: str = "train",
    df=None,
    max_msgs: int = 30,
    mark_digits: bool = False,
    show_target: bool = True,
):
    """Напечатать диалог с ролями покупателя и продавца по-русски."""
    import re

    if df is None:
        df = load_split(split)
    rows = df[df["chat_id"].astype(str) == str(chat_id)]
    if rows.empty:
        raise KeyError(f"chat_id {chat_id} не найден в разбиении {split}")
    row = rows.iloc[0]
    header = (
        f"[{split}] chat_id={row.chat_id}  "
        f"вертикаль={vertical_ru(row.vertical)}"
    )
    if show_target and "target" in df.columns:
        header += f"  эталон={row.target!r}"
    print(header)
    msgs = row["msgs"]
    for i, m in enumerate(msgs[:max_msgs]):
        side = "ПРОДАВЕЦ  " if m.get("side") else "ПОКУПАТЕЛЬ"
        text = (m.get("text") or "").replace("\n", " / ")
        if mark_digits and not m.get("side"):
            text = re.sub(r"\S*\d\S*", lambda mm: "[" + mm.group(0) + "]", text)
        print(f"  {i:2d} {side} {text}")
    if len(msgs) > max_msgs:
        print(f"  ... ещё сообщений: {len(msgs) - max_msgs}")
    return row
