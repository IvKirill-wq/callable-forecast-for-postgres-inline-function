"""
Модели прогноза: три формулы и доверительные интервалы к ним.

Ничего обучаемого здесь нет и быть не должно. `naive` — это последнее
значение, `drift` — последнее плюс средний наклон, `seasonal_naive` —
повторение последнего сезона. Ни датасета, ни подбора параметров, ни numpy:
модуль импортируется внутри backend'а Postgres через `plpython3u`, где каждый
импорт стоит памяти на каждое соединение и живёт до конца сессии.

ETS и ARIMA сознательно отсутствуют. Им нужен `statsmodels`, а с ним numpy и
scipy — под сотню мегабайт на соединение; это допустимо в батче, который
считает прогнозы отдельным процессом, но не внутри запроса. Если профиль
рекомендует `ets`, диспетчер понижает выбор до ближайшей формулы и говорит об
этом предупреждением, а не молча.

Три формулы здесь не «замена библиотеке», а две других роли:

1. **База отсчёта.** MASE — это ошибка модели, поделённая на ошибку наивного
   прогноза. Без `seasonal_naive` метрику, по которой сравнивают всё
   остальное, просто не посчитать.
2. **Запасной путь.** Решающая таблица профилировщика на плохой сетке,
   короткой истории и константе разрешает только `naive` и `drift`. В этих
   случаях никакая библиотека не подключится, а ответ выдать надо.

Интервалы считаются по стандартным формулам для эталонных методов
(Hyndman & Athanasopoulos, «Forecasting: Principles and Practice», §5.5):
оценка σ̂ берётся по остаткам того же метода на истории, а разброс растёт с
горизонтом по своему закону для каждого метода. Это не «±15% на глаз»:
интервал выводится из того, насколько метод ошибался на этих же данных.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime
from statistics import NormalDist
from typing import Any, Dict, List, Optional, Tuple

from .resample import Series

__all__ = [
    "Forecast",
    "forecast",
    "MODELS",
    "DEFAULT_LEVEL",
    "W_NO_FORECAST",
    "W_MODEL_DOWNGRADED",
    "W_MODEL_NOT_FEASIBLE",
    "W_CLIPPED",
    "W_ZERO_VARIANCE",
    "W_NO_INTERVAL",
]

#: Модели, которые этот модуль умеет. Порядок — по возрастанию требований
#: к данным: `naive` работает всегда, `seasonal_naive` требует сезона и
#: полного последнего сезона в сетке.
MODELS = ("naive", "drift", "seasonal_naive")

#: Уровень доверия по умолчанию.
DEFAULT_LEVEL = 0.95

#: Чем заменяется рекомендация профилировщика, если она требует statsmodels.
#: Понижение всегда до ближайшей формулы с тем же поведением по сезонности.
_DOWNGRADE = {"ets": "drift", "ets_seasonal": "seasonal_naive"}


# --------------------------------------------------------------------------- #
# Коды предупреждений
# --------------------------------------------------------------------------- #

W_NO_FORECAST = "no_forecast"
W_MODEL_DOWNGRADED = "model_downgraded"
W_MODEL_NOT_FEASIBLE = "model_not_feasible"
W_CLIPPED = "forecast_clipped"
W_ZERO_VARIANCE = "zero_variance"
W_NO_INTERVAL = "no_interval"


# --------------------------------------------------------------------------- #
# Результат
# --------------------------------------------------------------------------- #

@dataclass
class Forecast:
    """Прогноз на h шагов вперёд — то, что SQL-слой отдаёт как RETURNS TABLE."""

    ts: List[datetime]                  #: метки будущих точек
    yhat: List[float]                   #: точечный прогноз
    lower: List[float]                  #: нижняя граница интервала
    upper: List[float]                  #: верхняя граница интервала
    model: str                          #: какая формула сработала
    level: float                        #: уровень доверия интервала
    sigma: Optional[float] = None       #: σ̂ по остаткам метода на истории
    season: Optional[int] = None
    n_fit: int = 0                       #: по скольким узлам сетки считалось
    warnings: List[str] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.ts)

    def rows(self) -> List[Tuple[datetime, float, float, float]]:
        """Строки для `RETURNS TABLE (ts, yhat, yhat_lower, yhat_upper)`."""
        return list(zip(self.ts, self.yhat, self.lower, self.upper))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "horizon": len(self.ts),
            "ts_first": self.ts[0] if self.ts else None,
            "ts_last": self.ts[-1] if self.ts else None,
            "model": self.model,
            "level": self.level,
            "sigma": self.sigma,
            "season": self.season,
            "n_fit": self.n_fit,
            "warnings": list(self.warnings),
        }


# --------------------------------------------------------------------------- #
# Доступ к наблюдённым узлам
# --------------------------------------------------------------------------- #

def _observed(y: List[Optional[float]]) -> List[Tuple[int, float]]:
    """Наблюдённые узлы как (номер, значение).

    Пропуски в сетке не вычёркиваются, а пропускаются вместе со своим
    номером: `drift` обязан считать наклон на номерах узлов, а не на порядке
    наблюдений, иначе дыра в середине сжимает ряд и завышает наклон.
    """
    return [(i, float(v)) for i, v in enumerate(y) if v is not None]


def _consecutive_diffs(y: List[Optional[float]]) -> List[float]:
    """Разности соседних узлов, у которых известны оба значения."""
    out = []
    for i in range(1, len(y)):
        a, b = y[i - 1], y[i]
        if a is not None and b is not None:
            out.append(float(b) - float(a))
    return out


def _seasonal_diffs(y: List[Optional[float]], m: int) -> List[float]:
    out = []
    for i in range(m, len(y)):
        a, b = y[i - m], y[i]
        if a is not None and b is not None:
            out.append(float(b) - float(a))
    return out


def _sigma(squares: List[float], dof_used: int) -> Optional[float]:
    """σ̂ по остаткам: корень из средней квадратичной ошибки метода.

    `dof_used` — число оценённых по данным параметров: 0 для naive и
    seasonal_naive, 1 для drift (наклон). Делитель уменьшается на него,
    иначе интервал систематически занижен.
    """
    k = len(squares) - dof_used
    if k < 1:
        return None
    return math.sqrt(sum(squares) / k)


# --------------------------------------------------------------------------- #
# Формулы
# --------------------------------------------------------------------------- #

def _naive(y: List[Optional[float]], h: int) -> Tuple[List[float], Optional[float]]:
    """Прогноз = последнее известное значение. Разброс: σ̂·√h.

    Случайное блуждание: каждый шаг вперёд добавляет к неопределённости
    одну и ту же дисперсию, поэтому интервал расширяется как корень из
    горизонта, а не линейно.
    """
    obs = _observed(y)
    last = obs[-1][1]
    diffs = _consecutive_diffs(y)
    sigma = _sigma([d * d for d in diffs], 0)
    return [last] * h, sigma


def _drift(y: List[Optional[float]], h: int) -> Tuple[List[float], Optional[float]]:
    """Прогноз = последнее значение плюс средний наклон истории.

    Наклон — это ровно прямая через первую и последнюю точки, то есть
    среднее приращение на узел. Разброс: σ̂·√(h·(1 + h/T)) — к обычному
    накоплению добавляется неопределённость самого наклона, поэтому
    интервал расширяется быстрее, чем у naive.
    """
    obs = _observed(y)
    (i_first, v_first), (i_last, v_last) = obs[0], obs[-1]
    span = i_last - i_first
    slope = (v_last - v_first) / span if span else 0.0

    # Прогноз отсчитывается от конца сетки, а не от последнего наблюдения:
    # если хвост сетки пустует, шагов вперёд больше, чем номер точки прогноза.
    tail = len(y) - 1 - i_last
    yhat = [v_last + slope * (tail + j) for j in range(1, h + 1)]

    squares = [(d - slope) ** 2 for d in _consecutive_diffs(y)]
    return yhat, _sigma(squares, 1)


def _seasonal_naive(
    y: List[Optional[float]], h: int, m: int
) -> Tuple[List[float], Optional[float]]:
    """Прогноз = значение из того же места прошлого сезона.

    Разброс: σ̂·√(k+1), где k — сколько полных сезонов укладывается в
    горизонт. Внутри одного сезона вперёд интервал не растёт: прогноз на
    январь опирается на прошлый январь независимо от того, январь это
    следующий месяц или двенадцатый.
    """
    last_season = y[len(y) - m:]
    yhat = [float(last_season[j % m]) for j in range(h)]  # type: ignore[arg-type]
    squares = [d * d for d in _seasonal_diffs(y, m)]
    return yhat, _sigma(squares, 0)


def _spread(model: str, sigma: float, h: int, n: int, m: Optional[int]) -> List[float]:
    """Множители разброса по горизонту для каждого метода."""
    if model == "naive":
        return [sigma * math.sqrt(j) for j in range(1, h + 1)]
    if model == "drift":
        return [sigma * math.sqrt(j * (1.0 + j / n)) for j in range(1, h + 1)]
    # seasonal_naive
    mm = m or 1
    return [sigma * math.sqrt((j - 1) // mm + 1) for j in range(1, h + 1)]


# --------------------------------------------------------------------------- #
# Выбор модели
# --------------------------------------------------------------------------- #

def _can(model: str, series: Series, season: Optional[int]) -> bool:
    """Можно ли посчитать эту формулу на этих данных.

    Вопрос не о том, разумна ли модель — это дело решающей таблицы
    профилировщика, — а о том, хватает ли данных на саму арифметику.
    """
    obs = _observed(series.y)
    if model == "naive":
        return len(obs) >= 1
    if model == "drift":
        return len(obs) >= 2
    if model == "seasonal_naive":
        if not season or len(series.y) < season:
            return False
        # Повторять можно только полный последний сезон: дыра в нём
        # превратилась бы в дыру в прогнозе.
        return all(v is not None for v in series.y[len(series.y) - season:])
    return False


def _pick(series: Series, season: Optional[int], warnings: List[str]) -> Optional[str]:
    """Выбрать модель по профилю, понизив рекомендации, требующие statsmodels."""
    p = series.profile
    candidates: List[str] = []

    if p is not None:
        if p.recommended_model:
            candidates.append(p.recommended_model)
        candidates.extend(reversed(p.feasible_models))
    candidates.extend(("drift", "naive"))

    downgraded = False
    for raw in candidates:
        name = _DOWNGRADE.get(raw, raw)
        if name != raw:
            downgraded = True
        if name in MODELS and _can(name, series, season):
            if downgraded and W_MODEL_DOWNGRADED not in warnings:
                warnings.append(W_MODEL_DOWNGRADED)
            return name
    return None


# --------------------------------------------------------------------------- #
# Основная функция
# --------------------------------------------------------------------------- #

def forecast(
    series: Series,
    h: Optional[int] = None,
    *,
    model: Optional[str] = None,
    level: float = DEFAULT_LEVEL,
    clip: Optional[bool] = None,
) -> Forecast:
    """Построить прогноз по ряду на ровной сетке.

    :param series: выход `resample()`
    :param h: горизонт; None — взять `recommended_horizon` из профиля
    :param model: формула из :data:`MODELS`; None — выбрать по профилю
    :param level: уровень доверия интервала, 0 < level < 1
    :param clip: обрезать прогноз и нижнюю границу по нулю; None — решить по
        профилю (`is_nonnegative`): у ряда, где не было отрицательных
        значений, отрицательный прогноз почти всегда бессмыслен

    Ряд, на котором прогноз невозможен (`status='insufficient_data'` или
    вообще нет наблюдений), даёт **пустой** `Forecast` с предупреждением,
    а не исключение: в SQL это ноль строк, что и требуется.

    `ValueError` — только на неинтерпретируемом входе: неизвестная модель,
    отрицательный горизонт, `level` вне (0, 1), затребованная модель, которую
    на этих данных не посчитать.
    """
    if model is not None and model not in MODELS:
        raise ValueError(
            "неизвестная модель %r, допустимы: %s" % (model, ", ".join(MODELS))
        )
    if not 0.0 < level < 1.0:
        raise ValueError("level должен лежать в (0, 1), получено %r" % (level,))

    p = series.profile
    warnings: List[str] = []
    season = series.season

    if h is None:
        if p is None:
            raise ValueError("горизонт не задан, а профиля для рекомендации нет")
        h = p.recommended_horizon
    if h < 0:
        raise ValueError("горизонт не может быть отрицательным: %d" % h)

    def empty(reason: str, name: str = "none") -> Forecast:
        return Forecast(
            ts=[], yhat=[], lower=[], upper=[], model=name, level=level,
            season=season, n_fit=len(series.y), warnings=warnings + [reason],
        )

    if p is not None and not p.ok:
        return empty(W_NO_FORECAST)
    if not _observed(series.y):
        return empty(W_NO_FORECAST)

    # --- какая формула -----------------------------------------------------
    if model is None:
        chosen = _pick(series, season, warnings)
        if chosen is None:
            return empty(W_NO_FORECAST)
    else:
        chosen = model
        if not _can(chosen, series, season):
            raise ValueError(
                "модель %r на этих данных не считается: "
                "не хватает наблюдений, сезона или полного последнего сезона" % chosen
            )
        if p is not None and chosen not in p.feasible_models:
            # Явно затребованная модель исполняется, но профиль был против:
            # это переопределение, и оно должно быть видно в отчёте.
            warnings.append(W_MODEL_NOT_FEASIBLE)

    if h == 0:
        return Forecast(
            ts=[], yhat=[], lower=[], upper=[], model=chosen, level=level,
            season=season, n_fit=len(series.y), warnings=warnings,
        )

    # --- точечный прогноз --------------------------------------------------
    if chosen == "naive":
        yhat, sigma = _naive(series.y, h)
    elif chosen == "drift":
        yhat, sigma = _drift(series.y, h)
    else:
        yhat, sigma = _seasonal_naive(series.y, h, season)  # type: ignore[arg-type]

    # --- интервал ----------------------------------------------------------
    if sigma is None:
        # Остатков не хватило даже на одну степень свободы: честной оценки
        # разброса нет, и выдумывать её нельзя.
        warnings.append(W_NO_INTERVAL)
        lower, upper = list(yhat), list(yhat)
    else:
        if sigma == 0.0:
            # Константа или идеальная линия: метод не ошибался ни разу.
            # Интервал нулевой ширины честен, но о нём надо сказать.
            warnings.append(W_ZERO_VARIANCE)
        z = NormalDist().inv_cdf(0.5 + level / 2.0)
        spread = _spread(chosen, sigma, h, len(series.y), season)
        lower = [v - z * s for v, s in zip(yhat, spread)]
        upper = [v + z * s for v, s in zip(yhat, spread)]

    # --- обрезка по нулю ---------------------------------------------------
    if clip is None:
        do_clip = p.is_nonnegative if p is not None else False
    else:
        do_clip = bool(clip)
    if do_clip:
        if any(v < 0 for v in yhat + lower + upper):
            warnings.append(W_CLIPPED)
        yhat = [max(0.0, v) for v in yhat]
        lower = [max(0.0, v) for v in lower]
        upper = [max(0.0, v) for v in upper]

    return Forecast(
        ts=series.future_ts(h),
        yhat=yhat,
        lower=lower,
        upper=upper,
        model=chosen,
        level=level,
        sigma=sigma,
        season=season,
        n_fit=len(series.y),
        warnings=warnings,
    )
