"""
Тесты моделей. Только unittest из стандартной библиотеки:

    cd /path/to/forecast_SP && python3 -m unittest discover -v

Формулы проверяются на рядах, где правильный ответ известен точно (прямая,
чистая сезонная волна, константа), а не «примерно похож». Интервалы — по
закону роста: √h у naive, ступенька раз в сезон у seasonal_naive, быстрее
корня у drift.
"""

import math
import random
import unittest
from datetime import datetime, timedelta

from forecast_core import resample
from forecast_core.models import (
    DEFAULT_LEVEL,
    W_CLIPPED,
    W_MODEL_DOWNGRADED,
    W_MODEL_NOT_FEASIBLE,
    W_NO_FORECAST,
    W_ZERO_VARIANCE,
    forecast,
)


# --------------------------------------------------------------------------- #
# Генераторы рядов
# --------------------------------------------------------------------------- #

def add_months(d, k):
    total = (d.year * 12 + d.month - 1) + k
    return d.replace(year=total // 12, month=total % 12 + 1)


def monthly(n, start=datetime(2019, 1, 1)):
    return [add_months(start, i) for i in range(n)]


def line(n, level=100.0, slope=1.0):
    return [level + slope * i for i in range(n)]


def seasonal(n, period=12, level=100.0, slope=0.5, amp=20.0):
    return [
        level + slope * i + amp * math.sin(2 * math.pi * (i % period) / period)
        for i in range(n)
    ]


def noisy(n, level=100.0, slope=1.0, sd=4.0, seed=17):
    """Прямая с шумом: сезонности нет, но σ̂ больше нуля.

    Пила с периодом 2 для этого не годится: 12 кратно 2, поэтому её
    автокорреляция на лаге 12 равна ровно 1, и профиль честно находит
    сезонность m=12 — см. тест в test_profiler.py.
    """
    rng = random.Random(seed)
    return [level + slope * i + rng.gauss(0, sd) for i in range(n)]


def grid(n=48, values=None, **kw):
    ts = monthly(n)
    return resample(ts, values if values is not None else line(n), **kw)


# --------------------------------------------------------------------------- #
# Точечный прогноз
# --------------------------------------------------------------------------- #

class TestPointForecast(unittest.TestCase):

    def test_naive_repeats_last_value(self):
        f = forecast(grid(48), 5, model="naive")
        self.assertEqual(f.model, "naive")
        self.assertEqual(f.yhat, [147.0] * 5)

    def test_drift_continues_the_line_exactly(self):
        f = forecast(grid(48), 5, model="drift")
        # ряд 100..147 с шагом 1, значит продолжение — 148..152
        self.assertEqual(f.yhat, [148.0, 149.0, 150.0, 151.0, 152.0])

    def test_seasonal_naive_repeats_last_season(self):
        s = grid(48, seasonal(48))
        f = forecast(s, 12, model="seasonal_naive")
        self.assertEqual(f.yhat, s.values[-12:])

    def test_seasonal_naive_wraps_beyond_one_season(self):
        s = grid(48, seasonal(48))
        f = forecast(s, 30, model="seasonal_naive")
        last = s.values[-12:]
        self.assertEqual(f.yhat, (last * 3)[:30])

    def test_drift_slope_uses_node_numbers_not_observation_count(self):
        """Дыра в середине не должна сжимать ряд и завышать наклон."""
        ts, y = monthly(24), line(24)
        holes = (5, 6, 7, 8)
        s = resample(
            [t for i, t in enumerate(ts) if i not in holes],
            [v for i, v in enumerate(y) if i not in holes],
            gap_policy="null",
        )
        self.assertEqual(len(s), 24)
        f = forecast(s, 3, model="drift")
        # наклон обязан остаться 1.0, а не 23/19
        self.assertEqual(f.yhat, [124.0, 125.0, 126.0])

    def test_forecast_origin_is_end_of_grid_not_last_observation(self):
        """Пустой хвост сетки: шагов вперёд больше, чем номер точки прогноза."""
        s = grid(12)
        s.y[-1] = None                      # узел 11 пустует, последнее наблюдение — узел 10
        f = forecast(s, 2, model="drift")
        self.assertEqual(f.yhat, [112.0, 113.0])
        self.assertEqual(f.ts, s.future_ts(2))

        n = forecast(s, 2, model="naive")
        self.assertEqual(n.yhat, [110.0, 110.0])

    def test_timestamps_match_future_ts(self):
        s = grid(48, seasonal(48))
        f = forecast(s, 6)
        self.assertEqual(f.ts, s.future_ts(6))
        self.assertEqual(f.ts[0], datetime(2023, 1, 1))

    def test_month_end_convention_survives_into_forecast(self):
        import calendar

        ts = []
        for i in range(24):
            total = 2019 * 12 + i
            yy, mm = total // 12, total % 12 + 1
            ts.append(datetime(yy, mm, calendar.monthrange(yy, mm)[1]))
        s = resample(ts, line(24))
        f = forecast(s, 3, model="drift")
        self.assertEqual(
            f.ts, [datetime(2021, 1, 31), datetime(2021, 2, 28), datetime(2021, 3, 31)]
        )


# --------------------------------------------------------------------------- #
# Интервалы
# --------------------------------------------------------------------------- #

class TestIntervals(unittest.TestCase):

    def width(self, f, i):
        return f.upper[i] - f.lower[i]

    def test_interval_is_symmetric_around_point(self):
        f = forecast(grid(48, noisy(48)), 6, model="naive")
        for i in range(6):
            self.assertAlmostEqual(
                f.yhat[i] - f.lower[i], f.upper[i] - f.yhat[i], places=9
            )

    def test_naive_width_grows_as_sqrt_h(self):
        f = forecast(grid(48, noisy(48)), 9, model="naive")
        base = self.width(f, 0)
        for h in (1, 4, 9):
            self.assertAlmostEqual(self.width(f, h - 1), base * math.sqrt(h), places=9)

    def test_seasonal_naive_width_steps_once_per_season(self):
        s = grid(48, seasonal(48))
        f = forecast(s, 25, model="seasonal_naive")
        first = [self.width(f, i) for i in range(12)]
        second = [self.width(f, i) for i in range(12, 24)]
        self.assertEqual(len(set(round(w, 9) for w in first)), 1, "внутри сезона ровно")
        self.assertEqual(len(set(round(w, 9) for w in second)), 1)
        self.assertAlmostEqual(second[0], first[0] * math.sqrt(2), places=9)

    def test_drift_interval_is_wider_than_naive(self):
        """У drift к накоплению добавляется неопределённость самого наклона."""
        s = grid(48, noisy(48))
        d = forecast(s, 12, model="drift")
        n = forecast(s, 12, model="naive")
        self.assertGreater(self.width(d, 11), self.width(n, 11))

    def test_sigma_is_exact_on_known_series(self):
        """Сезонные остатки ряда 100+0.5i+20sin — ровно 0.5*12 = 6."""
        f = forecast(grid(48, seasonal(48)), 12, model="seasonal_naive")
        self.assertAlmostEqual(f.sigma, 6.0, places=9)
        z = 1.959963984540054
        self.assertAlmostEqual(f.upper[0] - f.yhat[0], z * 6.0, places=6)

    def test_level_changes_width(self):
        s = grid(48, noisy(48))
        narrow = forecast(s, 6, model="naive", level=0.80)
        wide = forecast(s, 6, model="naive", level=0.99)
        self.assertLess(self.width(narrow, 0), self.width(wide, 0))
        self.assertEqual(narrow.level, 0.80)

    def test_constant_series_gives_zero_width_interval(self):
        s = grid(24, [7.0] * 24)
        f = forecast(s, 4)
        self.assertEqual(f.model, "naive")
        self.assertEqual(f.yhat, [7.0] * 4)
        self.assertEqual(f.sigma, 0.0)
        self.assertEqual(f.lower, [7.0] * 4)
        self.assertEqual(f.upper, [7.0] * 4)
        self.assertIn(W_ZERO_VARIANCE, f.warnings)

    def test_default_level(self):
        f = forecast(grid(48, noisy(48)), 3)
        self.assertEqual(f.level, DEFAULT_LEVEL)


# --------------------------------------------------------------------------- #
# Выбор модели
# --------------------------------------------------------------------------- #

class TestModelChoice(unittest.TestCase):

    def test_ets_seasonal_recommendation_is_downgraded_to_seasonal_naive(self):
        s = grid(48, seasonal(48))
        self.assertEqual(s.profile.recommended_model, "ets_seasonal")
        f = forecast(s, 12)
        self.assertEqual(f.model, "seasonal_naive")
        self.assertIn(W_MODEL_DOWNGRADED, f.warnings)

    def test_ets_recommendation_is_downgraded_to_drift(self):
        s = grid(48, noisy(48))
        self.assertEqual(s.profile.recommended_model, "ets")
        f = forecast(s, 6)
        self.assertEqual(f.model, "drift")
        self.assertIn(W_MODEL_DOWNGRADED, f.warnings)

    def test_no_downgrade_warning_when_profile_already_names_a_formula(self):
        s = grid(8)                            # история короткая: только naive/drift
        self.assertEqual(s.profile.recommended_model, "drift")
        f = forecast(s, 2)
        self.assertEqual(f.model, "drift")
        self.assertNotIn(W_MODEL_DOWNGRADED, f.warnings)

    def test_explicit_model_overrides_profile(self):
        s = grid(48, seasonal(48))
        f = forecast(s, 4, model="naive")
        self.assertEqual(f.model, "naive")
        self.assertEqual(f.yhat, [s.values[-1]] * 4)

    def test_naive_and_drift_are_always_feasible(self):
        """Решающая таблица разрешает их всегда — даже на константе, где
        рекомендуется только naive. Поэтому на них предупреждения нет."""
        s = grid(24, [7.0] * 24)
        self.assertEqual(s.profile.feasible_models, ["naive", "drift"])
        self.assertEqual(s.profile.recommended_model, "naive")
        self.assertNotIn(W_MODEL_NOT_FEASIBLE, forecast(s, 2, model="drift").warnings)

    def test_model_outside_feasible_list_warns_but_runs(self):
        """Сезон найден, но сетке доверять нельзя: seasonal_naive посчитать
        можно, а профиль его не разрешает — это переопределение, и оно должно
        быть видно в отчёте."""
        holes = set(range(1, 36, 3))
        ts = [t for i, t in enumerate(monthly(48)) if i not in holes]
        y = [v for i, v in enumerate(seasonal(48)) if i not in holes]
        s = resample(ts, y, gap_policy="null")

        self.assertFalse(s.profile.grid_reliable)
        self.assertEqual(s.season, 12)
        self.assertNotIn("seasonal_naive", s.profile.feasible_models)

        f = forecast(s, 12, model="seasonal_naive")
        self.assertEqual(f.model, "seasonal_naive")
        self.assertIn(W_MODEL_NOT_FEASIBLE, f.warnings)
        # а сам по себе профиль на такой сетке сезонную модель не выберет
        self.assertNotEqual(forecast(s, 12).model, "seasonal_naive")

    def test_seasonal_naive_falls_back_when_last_season_has_a_hole(self):
        """Дыра в последнем сезоне превратилась бы в дыру в прогнозе."""
        ts, y = monthly(48), seasonal(48)
        s = resample(ts[:-3] + ts[-2:], y[:-3] + y[-2:], gap_policy="null")
        self.assertEqual(len(s), 48)
        f = forecast(s, 12)
        self.assertNotEqual(f.model, "seasonal_naive")
        with self.assertRaises(ValueError):
            forecast(s, 12, model="seasonal_naive")

    def test_seasonal_naive_without_season_raises(self):
        s = grid(48)                           # чистая прямая, сезонности нет
        self.assertIsNone(s.season)
        with self.assertRaises(ValueError):
            forecast(s, 4, model="seasonal_naive")


# --------------------------------------------------------------------------- #
# Обрезка по нулю
# --------------------------------------------------------------------------- #

class TestClipping(unittest.TestCase):

    def falling(self):
        return grid(24, [100.0 - 4.0 * i for i in range(24)])

    def test_nonnegative_series_clips_by_default(self):
        s = self.falling()
        self.assertTrue(s.profile.is_nonnegative)
        f = forecast(s, 5, model="drift")
        # продолжение прямой ушло бы в 4, 0, -4, -8, -12
        self.assertEqual(f.yhat, [4.0, 0.0, 0.0, 0.0, 0.0])
        self.assertTrue(all(v >= 0 for v in f.lower))
        self.assertIn(W_CLIPPED, f.warnings)

    def test_clip_can_be_switched_off(self):
        f = forecast(self.falling(), 5, model="drift", clip=False)
        self.assertEqual(f.yhat, [4.0, 0.0, -4.0, -8.0, -12.0])
        self.assertNotIn(W_CLIPPED, f.warnings)

    def test_series_with_negative_values_is_not_clipped(self):
        s = grid(24, [20.0 - 4.0 * i for i in range(24)])   # уходит в минус в истории
        self.assertFalse(s.profile.is_nonnegative)
        f = forecast(s, 3, model="drift")
        self.assertTrue(all(v < 0 for v in f.yhat))
        self.assertNotIn(W_CLIPPED, f.warnings)


# --------------------------------------------------------------------------- #
# Контракт
# --------------------------------------------------------------------------- #

class TestContract(unittest.TestCase):

    def test_insufficient_data_gives_empty_forecast_not_exception(self):
        s = resample(monthly(2), [1.0, 2.0])
        self.assertFalse(s.profile.ok)
        f = forecast(s, 4)
        self.assertEqual(len(f), 0)
        self.assertEqual(f.rows(), [])
        self.assertIn(W_NO_FORECAST, f.warnings)

    def test_horizon_defaults_to_profile_recommendation(self):
        s = grid(48, seasonal(48))
        self.assertEqual(s.profile.recommended_horizon, 12)
        self.assertEqual(len(forecast(s)), 12)

    def test_zero_horizon_is_empty_but_names_the_model(self):
        f = forecast(grid(48), 0, model="naive")
        self.assertEqual(len(f), 0)
        self.assertEqual(f.model, "naive")
        self.assertNotIn(W_NO_FORECAST, f.warnings)

    def test_bad_arguments_raise(self):
        s = grid(48)
        with self.assertRaises(ValueError):
            forecast(s, 4, model="prophet")
        with self.assertRaises(ValueError):
            forecast(s, -1)
        with self.assertRaises(ValueError):
            forecast(s, 4, level=0.0)
        with self.assertRaises(ValueError):
            forecast(s, 4, level=1.0)

    def test_horizon_required_when_series_has_no_profile(self):
        s = grid(48)
        s.profile = None
        with self.assertRaises(ValueError):
            forecast(s)
        self.assertEqual(len(forecast(s, 3, model="naive")), 3)

    def test_rows_and_to_dict(self):
        f = forecast(grid(48, seasonal(48)), 3)
        self.assertEqual(len(f.rows()), 3)
        self.assertEqual(len(f.rows()[0]), 4)
        d = f.to_dict()
        self.assertEqual(d["horizon"], 3)
        self.assertEqual(d["model"], "seasonal_naive")
        self.assertEqual(d["season"], 12)
        self.assertEqual(d["n_fit"], 48)

    def test_lower_never_exceeds_upper(self):
        for values in (line(48), seasonal(48), noisy(48), [7.0] * 48):
            for model in ("naive", "drift"):
                f = forecast(grid(48, values), 12, model=model)
                for lo, hi in zip(f.lower, f.upper):
                    self.assertLessEqual(lo, hi)

    def test_forecast_works_on_gappy_grid_left_as_null(self):
        """Профилировщик разрешает naive/drift на плохой сетке — модели обязаны
        это выдержать, не требуя заполнения пропусков."""
        ts = [datetime(2021, 1, 1) + timedelta(days=d) for d in (0, 3, 4, 11, 12, 19, 25, 26)]
        s = resample(ts, line(8), gap_policy="null")
        self.assertFalse(s.complete)
        f = forecast(s, 3)
        self.assertIn(f.model, ("naive", "drift"))
        self.assertEqual(len(f), 3)


if __name__ == "__main__":
    unittest.main()
