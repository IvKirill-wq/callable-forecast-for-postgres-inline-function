"""
Приведение ряда к ровной сетке — слой между профилировщиком и моделями.

Профилировщик только сообщает, что с рядом не так: сколько дубликатов, где
дыры, насколько регулярны метки. Исправлять — задача этого модуля, и он
исправляет **только то, что ему разрешили параметром**: политика схлопывания
дубликатов и политика заполнения пропусков приходят извне, потому что по
данным они неразрешимы. Месяц без записи о продажах — это обычно ноль, месяц
без записи о температуре — это пропуск; из массива чисел не видно, какой
случай перед нами.

Правила, которых модуль придерживается:

1. Только стандартная библиотека — модуль импортируется внутри backend'а
   Postgres через plpython3u (см. профилировщик).
2. Наблюдённые метки времени не переписываются. Узел, в котором было
   наблюдение, сохраняет свою исходную метку как есть; выдуманная метка
   появляется только у восстановленного узла, и иначе быть не может.
3. Нарезка на узлы берётся у профилировщика (`_period_index`), а не
   повторяется здесь. Если бы эти две реализации разошлись, профиль перестал
   бы описывать ту сетку, которую получают модели.

Выход — `Series`: ровная сетка, подходящая под `seasonal_naive` и ETS, плюс
`future_ts(h)` для метк будущих точек прогноза. Генерация будущих меток живёт
здесь, а не в моделях, потому что здесь уже известна календарная привязка
ряда (какое число месяца, какой день недели, какое время суток).
"""

from __future__ import annotations

import calendar
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .profiler import Profile, _as_datetime, _epoch_seconds, _period_index, profile

__all__ = [
    "Series",
    "resample",
    "GAP_POLICIES",
    "DUP_POLICIES",
    "W_COLLAPSED",
    "W_FILLED",
    "W_GAPS_REMAIN",
    "W_NO_GRID",
]


#: Чем заполнять пустой узел сетки.
#:
#: ``'null'``        — ничем, оставить None. Пропуск остаётся виден моделям,
#:                     которые умеют его пережить (naive, drift), и запрещает
#:                     те, которые не умеют. Значение по умолчанию: ресемплер
#:                     не должен придумывать данные, пока его не попросили.
#: ``'zero'``        — нулём. Продажи, отгрузки, количество обращений: нет
#:                     записи — значит ничего не произошло.
#: ``'locf'``        — последним известным значением (last observation carried
#:                     forward). Остатки на складе, задолженность, цена: не
#:                     менялось — значит осталось прежним.
#: ``'interpolate'`` — линейно между соседями. Измерения уровня: температура,
#:                     курс, показания счётчика.
GAP_POLICIES = ("null", "zero", "locf", "interpolate")

#: Что делать с несколькими записями в одном узле сетки.
#:
#: ``'mean'``  — среднее. Повторные измерения одной величины. По умолчанию:
#:               совпадает с тем, как дубликаты сводит профилировщик, считая
#:               автокорреляцию, то есть профиль описывает тот же ряд.
#: ``'sum'``   — сумма. Проводки, накладные, чеки: три документа за январь —
#:               это январский итог, а не три января. Для транзакционных
#:               данных нужна, как правило, именно она.
#: ``'last'``  — последняя запись в узле (по метке, при равных — по порядку
#:               во входе). Снимок состояния на конец периода.
#: ``'first'`` — первая запись в узле. Снимок на начало периода.
#: ``'max'``   — максимум в узле. Пиковые значения.
DUP_POLICIES = ("mean", "sum", "last", "first", "max")


# --------------------------------------------------------------------------- #
# Коды предупреждений
# --------------------------------------------------------------------------- #

W_COLLAPSED = "duplicates_collapsed"
W_FILLED = "gaps_filled"
W_GAPS_REMAIN = "gaps_remain"
W_NO_GRID = "no_grid"


# --------------------------------------------------------------------------- #
# Календарная привязка
# --------------------------------------------------------------------------- #

_CALENDAR_MONTHS = {"month": 1, "quarter": 3, "year": 12}

#: Профилировщик индексирует сутки и недели по календарю (`date.toordinal`),
#: поэтому номер узла всегда растёт на 1 за сутки/неделю. Длину шага для
#: восстановления метки берём номинальную, а не фактическую: на переходе на
#: летнее время фактическая разность равна 23 часам, и метки бы поехали.
_CALENDAR_FIXED = {"day": 86400.0, "week": 7 * 86400.0}


def _days_in_month(year: int, month: int) -> int:
    return calendar.monthrange(year, month)[1]


def _is_month_end(t: datetime) -> bool:
    return t.day == _days_in_month(t.year, t.month)


def _shift_months(ref: datetime, months: int, month_end: bool) -> datetime:
    """Сдвинуть метку на N календарных месяцев, сохранив привязку внутри месяца.

    Два разных соглашения, оба встречаются в учётных данных:

    * «первое число» (01.01, 01.02, ...) — день просто переносится;
    * «последнее число» (31.01, 28.02, 31.03, ...) — день пересчитывается по
      длине целевого месяца, иначе 31 января сдвинулось бы в 3 марта.

    Какое из них у ряда, решает `month_end`, выведенный по наблюдённым
    меткам. Для прочих чисел день зажимается по длине месяца: 31-е в
    30-дневном месяце становится 30-м, и следующий шаг снова даёт 31-е,
    потому что отсчёт всегда ведётся от исходной метки, а не от предыдущей.
    """
    total = ref.year * 12 + (ref.month - 1) + months
    year, month = total // 12, total % 12 + 1
    day = _days_in_month(year, month) if month_end else min(ref.day, _days_in_month(year, month))
    return ref.replace(year=year, month=month, day=day)


@dataclass
class _Anchor:
    """Как восстановить метку времени узла по его номеру."""

    kind: str
    ref_ts: datetime        #: метка первого наблюдённого узла
    ref_idx: int            #: его номер в сетке
    step_seconds: float     #: длина шага для некалендарных видов
    month_end: bool         #: ряд размечен последними числами месяца

    def ts_at(self, idx: int) -> datetime:
        delta = idx - self.ref_idx
        months = _CALENDAR_MONTHS.get(self.kind)
        if months is not None:
            return _shift_months(self.ref_ts, months * delta, self.month_end)
        # day / week / hour / minute / second / fixed — равные интервалы.
        # Для aware-меток с реальной таймзоной переход на летнее время
        # сдвинет стенные часы на час; профилировщик индексирует сутки по
        # календарю, поэтому номер узла при этом не страдает.
        return self.ref_ts + timedelta(seconds=self.step_seconds * delta)


# --------------------------------------------------------------------------- #
# Результат
# --------------------------------------------------------------------------- #

@dataclass
class Series:
    """Ряд на ровной сетке: вход для моделей."""

    ts: List[datetime]                  #: метки узлов, строго по возрастанию
    y: List[Optional[float]]            #: значения; None только при gap_policy='null'
    step: Optional[timedelta]
    step_kind: Optional[str]
    step_sql: Optional[str]
    season: Optional[int]               #: период из профиля, перенесён как есть
    gap_policy: str
    dup_policy: str
    filled: List[int] = field(default_factory=list)   #: номера восстановленных узлов
    collapsed: int = 0                  #: сколько записей схлопнуто дубликатами
    warnings: List[str] = field(default_factory=list)
    profile: Optional[Profile] = None
    _anchor: Optional[_Anchor] = None
    _last_idx: int = 0

    def __len__(self) -> int:
        return len(self.ts)

    @property
    def complete(self) -> bool:
        """Нет ни одного пустого узла — ряд годен для ETS и сезонных моделей."""
        return all(v is not None for v in self.y)

    @property
    def values(self) -> List[float]:
        """Значения без None. Поднимает ValueError, если сетка неполная.

        Модели вызывают это вместо `y`, чтобы не проверять полноту каждая
        по-своему и не получить None в середине арифметики.
        """
        if not self.complete:
            raise ValueError(
                "в сетке %d пустых узлов: нужен gap_policy, отличный от 'null'"
                % sum(1 for v in self.y if v is None)
            )
        return [float(v) for v in self.y]  # type: ignore[arg-type]

    def future_ts(self, h: int) -> List[datetime]:
        """Метки h будущих узлов, продолжающие сетку за последним наблюдением."""
        if h < 0:
            raise ValueError("горизонт не может быть отрицательным: %d" % h)
        if self._anchor is None:
            raise ValueError(
                "шаг ряда не определён, продолжить сетку нельзя (см. предупреждение %s)"
                % W_NO_GRID
            )
        return [self._anchor.ts_at(self._last_idx + i) for i in range(1, h + 1)]

    def rows(self) -> List[Tuple[datetime, Optional[float]]]:
        return list(zip(self.ts, self.y))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "n": len(self.ts),
            "ts_start": self.ts[0] if self.ts else None,
            "ts_end": self.ts[-1] if self.ts else None,
            "step": self.step,
            "step_kind": self.step_kind,
            "step_sql": self.step_sql,
            "season": self.season,
            "gap_policy": self.gap_policy,
            "dup_policy": self.dup_policy,
            "filled_count": len(self.filled),
            "collapsed": self.collapsed,
            "complete": self.complete,
            "warnings": list(self.warnings),
        }


# --------------------------------------------------------------------------- #
# Схлопывание дубликатов
# --------------------------------------------------------------------------- #

def _collapse(bucket: List[float], policy: str) -> float:
    if policy == "mean":
        return sum(bucket) / len(bucket)
    if policy == "sum":
        return sum(bucket)
    if policy == "last":
        return bucket[-1]
    if policy == "first":
        return bucket[0]
    return max(bucket)


# --------------------------------------------------------------------------- #
# Заполнение пропусков
# --------------------------------------------------------------------------- #

def _fill(values: List[Optional[float]], policy: str) -> Tuple[List[Optional[float]], List[int]]:
    """Заполнить пустые узлы согласно политике. Возвращает (значения, номера)."""
    if policy == "null":
        return values, []

    known = [i for i, v in enumerate(values) if v is not None]
    if not known:
        return values, []

    out: List[Optional[float]] = list(values)
    filled: List[int] = []

    if policy == "zero":
        for i, v in enumerate(out):
            if v is None:
                out[i] = 0.0
                filled.append(i)
        return out, filled

    # locf и interpolate осмысленны только внутри наблюдённого интервала.
    # Сетка строится от первого наблюдения до последнего, так что краевых
    # пропусков здесь не бывает — но если политику применят к чужому массиву,
    # края останутся None, а не будут выдуманы.
    first, last = known[0], known[-1]

    if policy == "locf":
        carry = out[first]
        for i in range(first, last + 1):
            if out[i] is None:
                out[i] = carry
                filled.append(i)
            else:
                carry = out[i]
        return out, filled

    # interpolate: линейно между ближайшими известными соседями
    for left, right in zip(known, known[1:]):
        if right - left == 1:
            continue
        y0, y1 = out[left], out[right]
        span = right - left
        for i in range(left + 1, right):
            out[i] = y0 + (y1 - y0) * (i - left) / span  # type: ignore[operator]
            filled.append(i)
    return out, filled


# --------------------------------------------------------------------------- #
# Основная функция
# --------------------------------------------------------------------------- #

def resample(
    ts: Sequence[Any],
    y: Sequence[Optional[float]],
    *,
    gap_policy: str = "null",
    dup_policy: str = "mean",
    prof: Optional[Profile] = None,
    step: Optional[timedelta] = None,
    season: Optional[int] = None,
) -> Series:
    """Привести ряд к ровной сетке.

    :param ts: метки времени (datetime или date), порядок не обязателен
    :param y: значения, допускается None
    :param gap_policy: чем заполнять дыры, см. :data:`GAP_POLICIES`
    :param dup_policy: как сводить дубликаты, см. :data:`DUP_POLICIES`
    :param prof: готовый профиль того же ряда; None — построить самому
    :param step: переопределение шага, передаётся в профилировщик
    :param season: переопределение периода, передаётся в профилировщик

    Исключения, как и в профилировщике, только на неинтерпретируемом входе:
    неизвестная политика плюс всё, на чём падает `profile()`. Остальное —
    предупреждения в `Series.warnings`.

    Профиль возвращается в `Series.profile` и описывает **исходный** ряд, а не
    результат: именно в нём видно, сколько дыр было заполнено и почему сетке
    нельзя было доверять. Решающая таблица здесь не пересчитывается — после
    заполнения пропусков список допустимых моделей может расшириться, и это
    решение принимает слой выбора модели, а не ресемплер.
    """
    if gap_policy not in GAP_POLICIES:
        raise ValueError(
            "неизвестный gap_policy %r, допустимы: %s" % (gap_policy, ", ".join(GAP_POLICIES))
        )
    if dup_policy not in DUP_POLICIES:
        raise ValueError(
            "неизвестный dup_policy %r, допустимы: %s" % (dup_policy, ", ".join(DUP_POLICIES))
        )

    p = prof if prof is not None else profile(ts, y, step=step, season=season)
    warnings: List[str] = []

    # Нормализуем вход так же, как это сделал профилировщик: date -> datetime,
    # сортировка по метке со стабильным порядком при равных метках.
    pairs = sorted(zip((_as_datetime(t) for t in ts), y), key=lambda pr: pr[0])

    # --- ряд без определённого шага ----------------------------------------
    # Одна уникальная метка, либо шаг переопределить не удалось: регулярной
    # сетки нет и построить её не из чего. Отдаём наблюдения как есть — пусть
    # дальше решает решающая таблица профиля, а не исключение отсюда.
    if p.step_kind is None or p.step is None:
        warnings.append(W_NO_GRID)
        obs = [(t, v) for t, v in pairs if v is not None]
        return Series(
            ts=[t for t, _ in obs],
            y=[float(v) for _, v in obs],  # type: ignore[arg-type]
            step=None,
            step_kind=None,
            step_sql=None,
            season=p.season,
            gap_policy=gap_policy,
            dup_policy=dup_policy,
            warnings=warnings,
            profile=p,
        )

    step_seconds = p.step.total_seconds() or 1.0
    origin = _epoch_seconds(pairs[0][0])

    # --- раскладка по узлам -------------------------------------------------
    buckets: Dict[int, List[float]] = {}
    label_of: Dict[int, datetime] = {}
    for t, v in pairs:
        idx = _period_index(t, p.step_kind, step_seconds, origin)
        # Метка узла — первая наблюдённая в нём. Наблюдения не переписываются.
        if idx not in label_of:
            label_of[idx] = t
        if v is not None:
            buckets.setdefault(idx, []).append(float(v))

    if not buckets:
        # Все значения NULL: узлов с данными нет, сетку строить не на чем.
        warnings.append(W_NO_GRID)
        return Series(
            ts=[], y=[], step=p.step, step_kind=p.step_kind, step_sql=p.step_sql,
            season=p.season, gap_policy=gap_policy, dup_policy=dup_policy,
            warnings=warnings, profile=p,
        )

    # Сетка натягивается от первого наблюдённого узла до последнего: крайние
    # NULL-ы в хвостах не превращаются в пропуски, которые надо чем-то закрыть.
    observed_idx = sorted(buckets)
    lo, hi = observed_idx[0], observed_idx[-1]

    collapsed = sum(len(b) - 1 for b in buckets.values())
    if collapsed:
        warnings.append(W_COLLAPSED)

    # --- календарная привязка ----------------------------------------------
    ref_idx = lo
    ref_ts = label_of[ref_idx]
    month_end = False
    if p.step_kind in _CALENDAR_MONTHS:
        observed_labels = [label_of[i] for i in observed_idx]
        # Соглашение «последнее число» признаётся только если ему следуют все
        # наблюдённые метки: одного 31-го числа среди первых чисел мало.
        month_end = all(_is_month_end(t) for t in observed_labels)
    anchor = _Anchor(
        kind=p.step_kind,
        ref_ts=ref_ts,
        ref_idx=ref_idx,
        step_seconds=_CALENDAR_FIXED.get(p.step_kind, step_seconds),
        month_end=month_end,
    )

    # --- сборка -------------------------------------------------------------
    out_ts: List[datetime] = []
    raw: List[Optional[float]] = []
    for idx in range(lo, hi + 1):
        out_ts.append(label_of[idx] if idx in label_of else anchor.ts_at(idx))
        bucket = buckets.get(idx)
        raw.append(_collapse(bucket, dup_policy) if bucket else None)

    values, filled = _fill(raw, gap_policy)
    if filled:
        warnings.append(W_FILLED)
    if any(v is None for v in values):
        warnings.append(W_GAPS_REMAIN)

    return Series(
        ts=out_ts,
        y=values,
        step=p.step,
        step_kind=p.step_kind,
        step_sql=p.step_sql,
        season=p.season,
        gap_policy=gap_policy,
        dup_policy=dup_policy,
        filled=filled,
        collapsed=collapsed,
        warnings=warnings,
        profile=p,
        _anchor=anchor,
        _last_idx=hi,
    )
