"""
Профилирование временного ряда перед прогнозом.

Задача модуля: по паре массивов (метки времени, значения) и без какого-либо
внешнего контекста определить шаг ряда, период сезонности, качество сетки
и набор моделей, которые на этих данных допустимы.

Два правила, которых модуль придерживается:

1. Только стандартная библиотека. Модуль импортируется внутри backend'а
   Postgres (plpython3u), где каждый лишний импорт стоит памяти на соединение.
2. Профилировщик ничего не исправляет. Он не сортирует "молча", не заполняет
   пропуски и не выкидывает дубликаты — он их считает и сообщает. Решение о
   ресемплинге принимает вызывающий слой на основании полученного профиля.

Все пороги вынесены в константы модуля и предназначены для настройки.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

__all__ = [
    "Profile",
    "profile",
    "MAX_SEASON",
    "MAX_N",
    "MIN_N",
    "MIN_N_FOR_MODEL",
    "STEP_CONSISTENCY_MIN",
    "COVERAGE_MIN",
    "SEASON_ACF_MIN",
    "INTERMITTENT_ZERO_SHARE",
]


# --------------------------------------------------------------------------- #
# Пороги
# --------------------------------------------------------------------------- #

#: Максимальный период сезонности. Классический ETS выше этого значения
#: расходится или считается неприемлемо долго, поэтому годовую сезонность на
#: суточных данных (m=365) мы сознательно не ловим.
MAX_SEASON = 52

#: Выше этой длины ряд помечается предупреждением: чистый Python внутри
#: backend'а не прерывается ни statement_timeout, ни отменой запроса.
MAX_N = 50_000

#: Меньше этого числа наблюдений прогноз не имеет смысла ни в каком виде.
MIN_N = 3

#: Меньше этого числа наблюдений допускаются только тривиальные модели.
MIN_N_FOR_MODEL = 10

#: Доля разностей, совпадающих с модальным шагом, ниже которой ряд считается
#: нерегулярным по времени.
STEP_CONSISTENCY_MIN = 0.9

#: Минимальная автокорреляция на лаге m, при которой сезонность признаётся.
SEASON_ACF_MIN = 0.2

#: Доля заполненных узлов сетки, ниже которой сетке нельзя доверять:
#: восстанавливать пришлось бы больше, чем наблюдалось.
COVERAGE_MIN = 0.8

#: Доля нулей, выше которой ряд считается прерывистым (intermittent).
INTERMITTENT_ZERO_SHARE = 0.3


# --------------------------------------------------------------------------- #
# Классификация шага
# --------------------------------------------------------------------------- #

_DAY = 86400.0

# (kind, номинал в секундах, нижняя граница, верхняя граница, SQL interval,
#  кандидат в период сезонности)
#
# Границы для календарных шагов намеренно широкие: месяц — это 28..31 день,
# а сутки при переходе на летнее время — 23 или 25 часов. Если сравнивать
# разности "как есть", у месячного ряда окажется четыре разных шага и
# согласованность ~0.4 на идеально ровных данных.
_BUCKETS: Tuple[Tuple[str, float, float, float, str, Optional[int]], ...] = (
    ("second",  1.0,          0.9,             1.1,             "1 second",  None),
    ("minute",  60.0,         55.0,            65.0,            "1 minute",  None),
    ("hour",    3600.0,       3540.0,          3660.0,          "1 hour",    24),
    ("day",     _DAY,         22 * 3600.0,     26 * 3600.0,     "1 day",     7),
    ("week",    7 * _DAY,     7 * _DAY - 7200, 7 * _DAY + 7200, "1 week",    52),
    ("month",   30.44 * _DAY, 27 * _DAY,       32 * _DAY,       "1 month",   12),
    ("quarter", 91.31 * _DAY, 88 * _DAY,       93 * _DAY,       "3 months",  4),
    ("year",    365.25 * _DAY, 360 * _DAY,     370 * _DAY,      "1 year",    None),
)

_BY_KIND = {b[0]: b for b in _BUCKETS}

#: Календарные шаги индексируются по календарю, а не делением на длительность:
#: "месяц" не является фиксированным интервалом.
_CALENDAR_KINDS = frozenset({"day", "week", "month", "quarter", "year"})

_EPOCH_NAIVE = datetime(1970, 1, 1)
_EPOCH_AWARE = datetime(1970, 1, 1, tzinfo=timezone.utc)


# --------------------------------------------------------------------------- #
# Коды предупреждений
# --------------------------------------------------------------------------- #

W_UNSORTED = "unsorted_input"
W_DUPLICATES = "duplicate_timestamps"
W_NULLS = "null_values"
W_GAPS = "gaps_in_grid"
W_LOW_COVERAGE = "low_coverage"
W_IRREGULAR = "irregular_step"
W_WEAK_SEASON = "weak_seasonality"
W_NO_SEASON = "no_seasonality_detected"
W_SEASON_TOO_LONG = "season_too_long"
W_CONSTANT = "constant_series"
W_INTERMITTENT = "intermittent_series"
W_NEGATIVE = "negative_values"
W_SHORT_HISTORY = "short_history"
W_TOO_LONG = "series_too_long"
W_INSUFFICIENT = "insufficient_data"

STATUS_OK = "ok"
STATUS_INSUFFICIENT = "insufficient_data"


# --------------------------------------------------------------------------- #
# Результат
# --------------------------------------------------------------------------- #

@dataclass
class Profile:
    """Всё, что удалось узнать о ряде, не зная его происхождения."""

    # --- объём ---
    n: int                              #: сколько пар пришло на вход
    n_effective: int                    #: сколько значений не NULL
    n_model: int                        #: сколько узлов сетки реально годны для модели
    n_unique_ts: int                    #: сколько различных меток времени
    null_count: int
    duplicate_count: int

    # --- время ---
    step: Optional[timedelta]           #: модальный шаг (для календарных — номинал)
    step_kind: Optional[str]            #: 'day' | 'month' | ... | 'fixed' | None
    step_sql: Optional[str]             #: строка для приведения к SQL interval
    step_consistency: Optional[float]   #: доля разностей, попавших в модальный шаг
    coverage: Optional[float]           #: доля заполненных узлов регулярной сетки
    gap_count: int                      #: сколько узлов сетки пустует
    grid_reliable: bool                 #: можно ли строить модель, требующую ровной сетки
    ts_start: Optional[datetime]
    ts_end: Optional[datetime]

    # --- сезонность ---
    season: Optional[int]               #: итоговый период; None = модель без сезонности
    season_candidate: Optional[int]     #: что предполагал шаг, до проверки по данным
    season_source: str                  #: 'detected' | 'override' | 'none'
    season_acf: Optional[float]         #: автокорреляция на лаге season_candidate

    # --- значения ---
    min_y: Optional[float]
    max_y: Optional[float]
    mean_y: Optional[float]
    zero_share: Optional[float]
    is_constant: bool
    is_intermittent: bool
    is_nonnegative: bool                #: True → прогноз стоит обрезать по нулю

    # --- вывод ---
    status: str                         #: 'ok' | 'insufficient_data'
    feasible_models: List[str] = field(default_factory=list)
    recommended_model: Optional[str] = None
    recommended_horizon: int = 0
    warnings: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.status == STATUS_OK

    def to_dict(self) -> Dict[str, Any]:
        """Плоский словарь — то, что SQL-слой отдаёт как строку RETURNS TABLE."""
        return {
            "n": self.n,
            "n_effective": self.n_effective,
            "n_model": self.n_model,
            "n_unique_ts": self.n_unique_ts,
            "null_count": self.null_count,
            "duplicate_count": self.duplicate_count,
            "step": self.step,
            "step_kind": self.step_kind,
            "step_sql": self.step_sql,
            "step_consistency": self.step_consistency,
            "coverage": self.coverage,
            "gap_count": self.gap_count,
            "grid_reliable": self.grid_reliable,
            "ts_start": self.ts_start,
            "ts_end": self.ts_end,
            "season": self.season,
            "season_candidate": self.season_candidate,
            "season_source": self.season_source,
            "season_acf": self.season_acf,
            "min_y": self.min_y,
            "max_y": self.max_y,
            "mean_y": self.mean_y,
            "zero_share": self.zero_share,
            "is_constant": self.is_constant,
            "is_intermittent": self.is_intermittent,
            "is_nonnegative": self.is_nonnegative,
            "status": self.status,
            "feasible_models": list(self.feasible_models),
            "recommended_model": self.recommended_model,
            "recommended_horizon": self.recommended_horizon,
            "warnings": list(self.warnings),
        }


# --------------------------------------------------------------------------- #
# Вспомогательные функции
# --------------------------------------------------------------------------- #

def _as_datetime(value: Any) -> datetime:
    """date -> datetime; datetime возвращается как есть."""
    if isinstance(value, datetime):
        return value
    if isinstance(value, date):
        return datetime(value.year, value.month, value.day)
    raise ValueError("метка времени должна быть datetime или date, получено %r" % (type(value).__name__,))


def _is_aware(t: datetime) -> bool:
    return t.tzinfo is not None and t.tzinfo.utcoffset(t) is not None


def _epoch_seconds(t: datetime) -> float:
    """Секунды от эпохи без обращения к локальной таймзоне.

    datetime.timestamp() для naive-метки трактует её как локальное время и
    вносит разрывы на переходах DST. Здесь этого не происходит.
    """
    base = _EPOCH_AWARE if _is_aware(t) else _EPOCH_NAIVE
    return (t - base).total_seconds()


def _classify_diff(seconds: float) -> str:
    """Метка ведра для одной разности.

    Не попавшие ни в одно календарное ведро разности группируются по точной
    длительности: так ряд с шагом "каждые два дня" остаётся регулярным, просто
    без сезонности.
    """
    for kind, _nominal, lo, hi, _sql, _season in _BUCKETS:
        if lo <= seconds <= hi:
            return kind
    return "fixed:%d" % round(seconds)


def _resolve_bucket(label: str) -> Tuple[str, timedelta, str, Optional[int]]:
    """Метка ведра -> (kind, номинальный шаг, SQL interval, кандидат сезона)."""
    if label.startswith("fixed:"):
        seconds = float(label.split(":", 1)[1])
        return "fixed", timedelta(seconds=seconds), "%d seconds" % int(seconds), None
    kind, nominal, _lo, _hi, sql, season = _BY_KIND[label]
    return kind, timedelta(seconds=nominal), sql, season


def _period_index(t: datetime, kind: str, step_seconds: float, origin: float) -> int:
    """Номер узла регулярной сетки, которому принадлежит метка.

    Календарные шаги считаются по календарю: иначе месячный ряд "поедет"
    из-за разной длины месяцев, а суточный — из-за переходов на летнее время.
    """
    if kind == "month":
        return t.year * 12 + (t.month - 1)
    if kind == "quarter":
        return t.year * 4 + (t.month - 1) // 3
    if kind == "year":
        return t.year
    if kind == "week":
        return t.date().toordinal() // 7
    if kind == "day":
        return t.date().toordinal()
    # hour / minute / second / fixed — привязка к сетке от первой метки
    return int(round((_epoch_seconds(t) - origin) / step_seconds))


def _acf_at_lag(grid: Sequence[Optional[float]], lag: int) -> Optional[float]:
    """Корреляция первых разностей с собой на заданном лаге.

    Дифференцирование убирает тренд: без него ACF растущего ряда высока на
    любом лаге и сезонность "обнаруживается" всегда. Пары, где одно из
    значений отсутствует (пропуск сетки), в расчёт не берутся.
    """
    if lag < 1 or len(grid) < lag + 2:
        return None

    diffs: List[Optional[float]] = []
    for i in range(1, len(grid)):
        prev, cur = grid[i - 1], grid[i]
        diffs.append(None if prev is None or cur is None else cur - prev)

    if sum(1 for d in diffs if d is not None) < 4:
        return None

    pairs = [
        (diffs[i], diffs[i + lag])
        for i in range(len(diffs) - lag)
        if diffs[i] is not None and diffs[i + lag] is not None
    ]
    if len(pairs) < 3:
        return None

    # Корреляция считается по самим парам, а не по всем наблюдениям: при
    # пропусках в сетке это разные выборки, и нормировка "ковариация пар на
    # дисперсию всех" даёт значения за пределами [-1, 1].
    xs = [a for a, _ in pairs]
    zs = [b for _, b in pairs]
    mx = sum(xs) / len(xs)
    mz = sum(zs) / len(zs)
    sxx = sum((x - mx) ** 2 for x in xs)
    szz = sum((z - mz) ** 2 for z in zs)
    if sxx <= 1e-12 or szz <= 1e-12:
        # Постоянные разности: линейный тренд или константа. Сезонности нет.
        return None

    sxz = sum((x - mx) * (z - mz) for x, z in pairs)
    return sxz / math.sqrt(sxx * szz)


# --------------------------------------------------------------------------- #
# Основная функция
# --------------------------------------------------------------------------- #

def profile(
    ts: Sequence[Any],
    y: Sequence[Optional[float]],
    *,
    step: Optional[timedelta] = None,
    season: Optional[int] = None,
    max_n: int = MAX_N,
) -> Profile:
    """Построить профиль ряда.

    :param ts: метки времени (datetime или date), порядок не обязателен
    :param y:  значения, допускается None на месте пропуска
    :param step: переопределение шага; None — определить по данным
    :param season: переопределение периода сезонности; None — определить по
        данным, 0 — принудительно отключить сезонность
    :param max_n: длина, выше которой выставляется предупреждение

    Исключение ValueError поднимается только на том, что нельзя
    интерпретировать: разная длина массивов, пустой вход, None в метках
    времени, смесь aware и naive меток. Всё остальное — предупреждения.
    """
    if len(ts) != len(y):
        raise ValueError("длины ts и y не совпадают: %d и %d" % (len(ts), len(y)))
    n = len(ts)
    if n == 0:
        raise ValueError("пустой ряд")

    # --- метки времени ------------------------------------------------------
    times: List[datetime] = []
    for i, raw in enumerate(ts):
        if raw is None:
            raise ValueError("ts[%d] is None: метка времени не может быть NULL" % i)
        times.append(_as_datetime(raw))

    awareness = {_is_aware(t) for t in times}
    if len(awareness) > 1:
        raise ValueError("в ts смешаны метки с таймзоной и без неё")

    warnings: List[str] = []

    pairs = list(zip(times, list(y)))
    if any(pairs[i][0] > pairs[i + 1][0] for i in range(n - 1)):
        warnings.append(W_UNSORTED)
        pairs.sort(key=lambda p: p[0])
    times = [p[0] for p in pairs]
    values = [p[1] for p in pairs]

    unique_times = sorted(set(times))
    n_unique_ts = len(unique_times)
    duplicate_count = n - n_unique_ts
    if duplicate_count:
        warnings.append(W_DUPLICATES)

    observed = [v for v in values if v is not None]
    null_count = n - len(observed)
    if null_count:
        warnings.append(W_NULLS)
    n_effective = len(observed)
    # Для решающей таблицы важны узлы сетки, а не записи: три записи с одной
    # и той же датой — это одно наблюдение, а не три.
    n_model = min(n_effective, n_unique_ts)

    if n > max_n:
        warnings.append(W_TOO_LONG)

    # --- шаг ----------------------------------------------------------------
    diffs = [
        (unique_times[i + 1] - unique_times[i]).total_seconds()
        for i in range(n_unique_ts - 1)
    ]

    step_kind: Optional[str] = None
    step_td: Optional[timedelta] = None
    step_sql: Optional[str] = None
    step_consistency: Optional[float] = None
    season_candidate: Optional[int] = None

    if step is not None:
        label = _classify_diff(step.total_seconds())
        step_kind, step_td, step_sql, season_candidate = _resolve_bucket(label)
        step_td = step
        if diffs:
            step_consistency = sum(1 for d in diffs if _classify_diff(d) == label) / len(diffs)
    elif diffs:
        labels = [_classify_diff(d) for d in diffs]
        modal_label, modal_count = Counter(labels).most_common(1)[0]
        step_consistency = modal_count / len(labels)
        step_kind, step_td, step_sql, season_candidate = _resolve_bucket(modal_label)
        # Для некалендарных шагов номинал заменяем на реально встречающийся:
        # так "1 day" остаётся ровно сутками, а не 24h±DST.
        if step_kind not in {"month", "quarter", "year"}:
            raw_modal = Counter(
                d for d, lab in zip(diffs, labels) if lab == modal_label
            ).most_common(1)[0][0]
            step_td = timedelta(seconds=raw_modal)

    if step_consistency is not None and step_consistency < STEP_CONSISTENCY_MIN:
        warnings.append(W_IRREGULAR)

    # --- сетка: покрытие и пропуски ----------------------------------------
    coverage: Optional[float] = None
    gap_count = 0
    grid: List[Optional[float]] = []

    if step_kind is not None and step_td is not None:
        origin = _epoch_seconds(unique_times[0])
        step_seconds = step_td.total_seconds() or 1.0
        idx_of = {
            t: _period_index(t, step_kind, step_seconds, origin) for t in unique_times
        }
        indices = sorted(set(idx_of.values()))
        span = indices[-1] - indices[0] + 1
        coverage = len(indices) / span
        gap_count = span - len(indices)
        if gap_count:
            warnings.append(W_GAPS)
        if coverage < COVERAGE_MIN:
            warnings.append(W_LOW_COVERAGE)

        # Плотная сетка для ACF: дубликаты усредняются.
        base = indices[0]
        buckets: List[List[float]] = [[] for _ in range(span)]
        for t, v in zip(times, values):
            if v is not None:
                buckets[idx_of[t] - base].append(v)
        grid = [sum(b) / len(b) if b else None for b in buckets]
    elif n_effective:
        coverage = 1.0
        grid = [v for v in values if v is not None]

    # --- статистика значений ------------------------------------------------
    min_y = min(observed) if observed else None
    max_y = max(observed) if observed else None
    mean_y = sum(observed) / len(observed) if observed else None
    zero_share = (sum(1 for v in observed if v == 0) / len(observed)) if observed else None
    is_constant = len(observed) >= 2 and min_y == max_y
    is_intermittent = bool(zero_share is not None and zero_share > INTERMITTENT_ZERO_SHARE)
    is_nonnegative = bool(observed) and min_y >= 0

    if is_constant:
        warnings.append(W_CONSTANT)
    if is_intermittent:
        warnings.append(W_INTERMITTENT)
    if observed and min_y < 0:
        warnings.append(W_NEGATIVE)

    # --- сезонность ---------------------------------------------------------
    season_final: Optional[int] = None
    season_source = "none"
    season_acf: Optional[float] = None

    if season is not None:
        season_source = "override"
        if season >= 2:
            season_final = season
            if season > MAX_SEASON:
                warnings.append(W_SEASON_TOO_LONG)
                season_final = MAX_SEASON
    else:
        candidate = season_candidate
        if candidate is not None and candidate > MAX_SEASON:
            warnings.append(W_SEASON_TOO_LONG)
            candidate = None
            season_candidate = None
        if candidate is not None:
            if n_model < 2 * candidate:
                warnings.append(W_SHORT_HISTORY)
            else:
                season_acf = _acf_at_lag(grid, candidate)
                threshold = max(SEASON_ACF_MIN, 2.0 / math.sqrt(n_model))
                if season_acf is not None and season_acf >= threshold:
                    season_final = candidate
                    season_source = "detected"
                    if n_model < 3 * candidate:
                        warnings.append(W_WEAK_SEASON)
                else:
                    warnings.append(W_NO_SEASON)

    # --- статус, модели, горизонт ------------------------------------------
    grid_reliable = (
        (step_consistency is None or step_consistency >= STEP_CONSISTENCY_MIN)
        and (coverage is None or coverage >= COVERAGE_MIN)
    )

    if n_model < MIN_N:
        status = STATUS_INSUFFICIENT
        warnings.append(W_INSUFFICIENT)
    else:
        status = STATUS_OK
        if n_model < MIN_N_FOR_MODEL and W_SHORT_HISTORY not in warnings:
            warnings.append(W_SHORT_HISTORY)

    feasible: List[str] = []
    recommended: Optional[str] = None
    horizon = 0

    if status == STATUS_OK:
        # ETS и сезонные модели предполагают ровную сетку. Если метки времени
        # нерегулярны или сетка в дырах, их нельзя предлагать до ресемплинга —
        # даже когда сезонность формально обнаружена.
        feasible.extend(["naive", "drift"])
        if season_final and grid_reliable:
            feasible.append("seasonal_naive")
        if grid_reliable and n_model >= MIN_N_FOR_MODEL and not is_constant and not is_intermittent:
            feasible.append("ets")
            if season_final:
                feasible.append("ets_seasonal")

        if is_constant:
            recommended = "naive"
        elif "ets_seasonal" in feasible:
            recommended = "ets_seasonal"
        elif "ets" in feasible:
            recommended = "ets"
        elif "seasonal_naive" in feasible:
            recommended = "seasonal_naive"
        elif is_intermittent:
            recommended = "naive"
        else:
            recommended = "drift"

        horizon = season_final if season_final else max(1, math.ceil(n_model / 10))
        horizon = min(horizon, max(1, n_model // 2))

    return Profile(
        n=n,
        n_effective=n_effective,
        n_model=n_model,
        n_unique_ts=n_unique_ts,
        null_count=null_count,
        duplicate_count=duplicate_count,
        step=step_td,
        step_kind=step_kind,
        step_sql=step_sql,
        step_consistency=step_consistency,
        coverage=coverage,
        gap_count=gap_count,
        grid_reliable=grid_reliable,
        ts_start=unique_times[0],
        ts_end=unique_times[-1],
        season=season_final,
        season_candidate=season_candidate,
        season_source=season_source,
        season_acf=season_acf,
        min_y=min_y,
        max_y=max_y,
        mean_y=mean_y,
        zero_share=zero_share,
        is_constant=is_constant,
        is_intermittent=is_intermittent,
        is_nonnegative=is_nonnegative,
        status=status,
        feasible_models=feasible,
        recommended_model=recommended,
        recommended_horizon=horizon,
        warnings=warnings,
    )
