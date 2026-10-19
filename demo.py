"""Быстрый глазной прогон профилировщика и ресемплера: python3 demo.py"""

import calendar
import math
from datetime import datetime, timedelta

from forecast_core import profile


def add_months(d, k):
    total = (d.year * 12 + d.month - 1) + k
    return d.replace(year=total // 12, month=total % 12 + 1)


def show(name, ts, y, **kw):
    p = profile(ts, y, **kw)
    print("=" * 78)
    print(name)
    print("-" * 78)
    print("  n=%d  n_model=%d  nulls=%d  dups=%d" % (p.n, p.n_model, p.null_count, p.duplicate_count))
    print("  шаг: %s (%s)  согласованность=%s  покрытие=%s  пропусков=%d  сетка_надёжна=%s"
          % (p.step_kind, p.step_sql,
             None if p.step_consistency is None else round(p.step_consistency, 3),
             None if p.coverage is None else round(p.coverage, 3),
             p.gap_count, p.grid_reliable))
    print("  сезон: %s (источник=%s, кандидат=%s, acf=%s)"
          % (p.season, p.season_source, p.season_candidate,
             None if p.season_acf is None else round(p.season_acf, 3)))
    print("  значения: min=%s max=%s нулей=%s const=%s intermittent=%s nonneg=%s"
          % (p.min_y, p.max_y,
             None if p.zero_share is None else round(p.zero_share, 3),
             p.is_constant, p.is_intermittent, p.is_nonnegative))
    print("  вывод: status=%s  модель=%s  горизонт=%d" % (p.status, p.recommended_model, p.recommended_horizon))
    print("  допустимы: %s" % (", ".join(p.feasible_models) or "—"))
    print("  warnings: %s" % (", ".join(p.warnings) or "—"))


M = [add_months(datetime(2019, 1, 1), i) for i in range(48)]
seasonal = [100 + 0.5 * i + 20 * math.sin(2 * math.pi * (i % 12) / 12) for i in range(48)]
trend = [100 + 0.7 * i for i in range(48)]

show("Месячный, тренд + сезонность, 4 года", M, seasonal)
show("Месячный, только тренд", M, trend)
show("Месячный с дырами и NULL-ами",
     [t for i, t in enumerate(M) if i not in (5, 6, 20)],
     [None if i == 3 else v for i, v in enumerate(seasonal) if i not in (5, 6, 20)])
show("Суточный с недельным циклом",
     [datetime(2021, 1, 1) + timedelta(days=i) for i in range(120)],
     [50 + 10 * math.sin(2 * math.pi * (i % 7) / 7) for i in range(120)])
show("Прерывистый спрос", M, [10.0 if i % 11 == 0 else 0.0 for i in range(48)])
show("Слишком короткий", M[:2], [1.0, 2.0])
show("Нерегулярные метки",
     [datetime(2021, 1, 1) + timedelta(days=d) for d in (0, 3, 4, 11, 12, 19, 25, 26, 33, 40, 41, 52)],
     list(range(12)))
show("Месячный с навязанным season=6", M, trend, season=6)


# --------------------------------------------------------------------------- #
# Ресемплер: та же картина, но после приведения к ровной сетке
# --------------------------------------------------------------------------- #

from forecast_core import resample


def show_grid(name, ts, y, **kw):
    s = resample(ts, y, **kw)
    print("=" * 78)
    print("РЕСЕМПЛЕР: %s" % name)
    print("-" * 78)
    print("  на входе %d записей -> на сетке %d узлов" % (len(ts), len(s)))
    print("  шаг: %s  сезон: %s  политики: gap=%s dup=%s"
          % (s.step_sql, s.season, s.gap_policy, s.dup_policy))
    print("  схлопнуто дубликатов: %d  восстановлено узлов: %d %s"
          % (s.collapsed, len(s.filled), s.filled[:8]))
    print("  сетка полна: %s" % s.complete)
    print("  первые узлы: %s" % ", ".join(
        "%s=%s" % (t.strftime("%Y-%m-%d"), "—" if v is None else round(v, 1))
        for t, v in s.rows()[:6]))
    if s.step_kind is not None:
        print("  метки прогноза на 3 шага: %s"
              % ", ".join(t.strftime("%Y-%m-%d") for t in s.future_ts(3)))
    print("  warnings: %s" % (", ".join(s.warnings) or "—"))


GAPPY_TS = [t for i, t in enumerate(M) if i not in (5, 6, 20)]
GAPPY_Y = [v for i, v in enumerate(seasonal) if i not in (5, 6, 20)]

show_grid("Месячный с дырами, пропуски как есть", GAPPY_TS, GAPPY_Y)
show_grid("Он же, дыры = ноль (продажи)", GAPPY_TS, GAPPY_Y, gap_policy="zero")
show_grid("Он же, дыры = прошлое значение (остатки)", GAPPY_TS, GAPPY_Y, gap_policy="locf")
show_grid("Он же, дыры = интерполяция (измерения)", GAPPY_TS, GAPPY_Y, gap_policy="interpolate")

def month_end(n, year=2019, month=1):
    """Разметка последним числом месяца: 31.01, 28.02, 31.03, ..."""
    out = []
    for i in range(n):
        total = year * 12 + (month - 1) + i
        yy, mm = total // 12, total % 12 + 1
        out.append(datetime(yy, mm, calendar.monthrange(yy, mm)[1]))
    return out


ME = month_end(24)
show_grid("Последнее число месяца, один месяц пропущен",
          [t for i, t in enumerate(ME) if i != 5],
          [v for i, v in enumerate(trend[:24]) if i != 5],
          gap_policy="locf")

show_grid("Три накладные за январь, суммируем",
          M[:24] + [datetime(2019, 1, 15), datetime(2019, 1, 28)],
          trend[:24] + [5.0, 7.0],
          dup_policy="sum")


# --------------------------------------------------------------------------- #
# Модели: прогноз с интервалом
# --------------------------------------------------------------------------- #

from forecast_core import forecast


def show_forecast(name, ts, y, h=None, **kw):
    s = resample(ts, y, gap_policy=kw.pop("gap_policy", "null"))
    f = forecast(s, h, **kw)
    print("=" * 78)
    print("ПРОГНОЗ: %s" % name)
    print("-" * 78)
    if not len(f):
        print("  прогноза нет: %s" % ", ".join(f.warnings))
        return
    print("  модель: %s  горизонт: %d  уровень: %.0f%%  season: %s"
          % (f.model, len(f), f.level * 100, f.season))
    print("  sigma: %s  узлов в истории: %d"
          % ("—" if f.sigma is None else round(f.sigma, 3), f.n_fit))
    for t, v, lo, hi in f.rows()[:6]:
        print("    %s  %9.2f   [%9.2f .. %9.2f]" % (t.strftime("%Y-%m-%d"), v, lo, hi))
    if len(f) > 6:
        print("    ... ещё %d точек" % (len(f) - 6))
    print("  warnings: %s" % (", ".join(f.warnings) or "—"))


show_forecast("Месячный, тренд + сезонность (профиль выбирает сам)", M, seasonal)
show_forecast("Он же, но принудительно naive", M, seasonal, 6, model="naive")
show_forecast("Месячный, только тренд", M, trend, 6)
show_forecast("Убывающий ряд: прогноз обрезан по нулю",
              M[:24], [100.0 - 4.0 * i for i in range(24)], 5)
show_forecast("Прерывистый спрос", M, [10.0 if i % 11 == 0 else 0.0 for i in range(48)], 6)
show_forecast("Слишком короткий", M[:2], [1.0, 2.0], 3)
