"""Ручная корректировка специалистом (ТЗ, ФТ-06): отметки артефактов, категории вопросов,
разметка стимулов. Все изменения попадают в журнал и далее — в протокол как ручные.

Состояние правок (`ManualEdits`) хранится отдельно от результата анализа: конвейер
применяет его к автоматической разметке при каждом запуске, поэтому правки
воспроизводимы и сериализуются в JSON вместе с протоколом.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime

import numpy as np
import pandas as pd

from .preprocess import ARTIFACT_COLUMNS
from .scoring import CATEGORY_LABELS

TEST_TARGET = "__test__"          # переопределение категории теста в целом
ACTION_LABELS = {
    "artifact_removed": "снята отметка артефакта",
    "artifact_restored": "восстановлена отметка артефакта",
    "artifact_added": "добавлена отметка артефакта",
    "artifact_deleted": "удалена ручная отметка",
    "category_changed": "изменена категория",
    "category_reset": "возвращена автоматическая категория",
    "stimuli_edited": "изменена разметка стимулов",
}
_ROUND = 3                        # точность сопоставления интервалов, с


def _key(r) -> tuple:
    g = r.get if isinstance(r, dict) else r.__getitem__
    return (str(g("channel")), round(float(g("start")), _ROUND), round(float(g("end")), _ROUND))


def target_label(target: str) -> str:
    return "тест в целом" if target == TEST_TARGET else f"вопрос {target}"


@dataclass
class ManualEdits:
    removed: list[dict] = field(default_factory=list)     # снятые автоматические отметки
    added: list[dict] = field(default_factory=list)       # ручные отметки
    categories: dict[str, dict] = field(default_factory=dict)  # цель → {category, comment}
    log: list[dict] = field(default_factory=list)         # журнал всех действий (только дополняется)

    # ------------------------------------------------------------ журнал
    def _record(self, action: str, target: str, old: str = "", new: str = "", comment: str = ""):
        self.log.append({"time": datetime.now().isoformat(timespec="seconds"), "action": action,
                         "target": target, "old": old, "new": new, "comment": comment.strip()})

    @property
    def empty(self) -> bool:
        return not (self.removed or self.added or self.categories)

    # ------------------------------------------------------------ артефакты
    def remove_artifact(self, row: dict, comment: str = "") -> None:
        """Снять автоматическую отметку (row — строка таблицы артефактов)."""
        if row.get("source") == "manual":
            self.added = [a for a in self.added if _key(a) != _key(row)]
            self._record("artifact_deleted", _describe(row), comment=comment)
            return
        if row.get("type") == "gap":
            raise ValueError("Отметку «gap» снять нельзя: на этом участке нет данных.")
        if any(_key(r) == _key(row) for r in self.removed):
            return
        self.removed.append({c: row[c] for c in ARTIFACT_COLUMNS})
        self._record("artifact_removed", _describe(row), comment=comment)

    def restore_artifact(self, row: dict, comment: str = "") -> None:
        n = len(self.removed)
        self.removed = [r for r in self.removed if _key(r) != _key(row)]
        if len(self.removed) < n:
            self._record("artifact_restored", _describe(row), comment=comment)

    def add_artifact(self, channel: str, start: float, end: float, comment: str = "") -> None:
        if not end > start:
            raise ValueError("Конец интервала должен быть позже начала.")
        row = {"type": "manual", "channel": channel, "start": float(start), "end": float(end),
               "source": "manual"}
        self.added.append(row)
        self._record("artifact_added", _describe(row), comment=comment)

    def apply_artifacts(self, auto: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
        """Автоматическая таблица → таблица с правками. Возвращает и предупреждения
        о снятых отметках, которых в автоматической разметке не нашлось."""
        keys = {_key(r) for r in self.removed}
        keep = auto[np.array([_key(r) not in keys for r in auto.to_dict("records")], bool)]
        found = {_key(r) for r in auto.to_dict("records")}
        warns = [f"Снятая вручную отметка не найдена в автоматической разметке: {_describe(r)}"
                 for r in self.removed if _key(r) not in found]
        out = pd.concat([keep, pd.DataFrame(self.added, columns=ARTIFACT_COLUMNS)],
                        ignore_index=True) if self.added else keep
        return out.sort_values(["start", "channel"]).reset_index(drop=True), warns

    # ------------------------------------------------------------ категории
    def set_category(self, target: str, category: str | None, auto_category: str,
                     comment: str = "") -> None:
        """category=None — вернуть автоматическую."""
        prev = self.categories.get(target, {}).get("category", auto_category)
        if category is None or category == auto_category:
            if target in self.categories:
                del self.categories[target]
                self._record("category_reset", target_label(target), CATEGORY_LABELS[prev],
                             CATEGORY_LABELS[auto_category], comment)
            return
        if category not in CATEGORY_LABELS:
            raise ValueError(f"Неизвестная категория: {category}")
        if category == prev:
            return
        self.categories[target] = {"category": category, "comment": comment.strip()}
        self._record("category_changed", target_label(target), CATEGORY_LABELS[prev],
                     CATEGORY_LABELS[category], comment)

    def category(self, target: str, auto_category: str) -> str:
        return self.categories.get(target, {}).get("category", auto_category)

    # ------------------------------------------------------------ стимулы
    def record_stimuli_edit(self, old: pd.DataFrame, new: pd.DataFrame, comment: str = "") -> None:
        cols = ["onset", "type", "question_id", "chart"]
        o, n = old[cols].reset_index(drop=True), new[cols].reset_index(drop=True)
        if len(o) == len(n):
            changed = int((o.astype(str) != n.astype(str)).any(axis=1).sum())
            what = f"изменено строк: {changed}"
        else:
            changed, what = abs(len(n) - len(o)), f"строк было {len(o)}, стало {len(n)}"
        if changed:
            self._record("stimuli_edited", "разметка стимулов", f"{len(o)} стимулов", what, comment)

    # ------------------------------------------------------------ сериализация
    def log_table(self) -> pd.DataFrame:
        t = pd.DataFrame(self.log, columns=["time", "action", "target", "old", "new", "comment"])
        t["action"] = t["action"].map(lambda a: ACTION_LABELS.get(a, a))
        return t

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, sort_keys=True)

    @classmethod
    def from_json(cls, s: str) -> "ManualEdits":
        return cls(**json.loads(s)) if s else cls()


def _describe(row) -> str:
    return f"{row['channel']} {float(row['start']):.2f}–{float(row['end']):.2f} с ({row['type']})"
