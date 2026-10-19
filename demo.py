"""Быстрый глазной прогон профилировщика: python3 demo.py"""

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
