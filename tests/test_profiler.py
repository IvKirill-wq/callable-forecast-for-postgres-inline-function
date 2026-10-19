"""
Тесты профилировщика. Только unittest из стандартной библиотеки:

    cd /path/to/forecast_SP && python3 -m unittest discover -v

Набор построен вокруг данных, на которых обобщённая функция падает в реальной
жизни: месячный шаг из 28/29/30/31 дня, переход на летнее время, пропуски в
сетке, дубликаты дат, константы, нули, нерегулярные метки.
"""

import math
import random
import unittest
from datetime import date, datetime, timedelta, timezone

from forecast_core import profile
from forecast_core.profiler import (
    MAX_SEASON,
    W_CONSTANT,
    W_DUPLICATES,
    W_GAPS,
    W_INSUFFICIENT,
    W_INTERMITTENT,
    W_IRREGULAR,
    W_LOW_COVERAGE,
    W_NEGATIVE,
    W_NO_SEASON,
    W_NULLS,
    W_SEASON_TOO_LONG,
    W_SHORT_HISTORY,
    W_TOO_LONG,
    W_UNSORTED,
    W_WEAK_SEASON,
)


# --------------------------------------------------------------------------- #
# Генераторы рядов
# --------------------------------------------------------------------------- #

def add_months(d: datetime, k: int) -> datetime:
    total = (d.year * 12 + d.month - 1) + k
    return d.replace(year=total // 12, month=total % 12 + 1)


def monthly(n, start=datetime(2019, 1, 1)):
    return [add_months(start, i) for i in range(n)]


def quarterly(n, start=datetime(2015, 1, 1)):
    return [add_months(start, 3 * i) for i in range(n)]


def yearly(n, start=datetime(2000, 1, 1)):
    return [start.replace(year=start.year + i) for i in range(n)]


def daily(n, start=datetime(2021, 1, 1)):
    return [start + timedelta(days=i) for i in range(n)]


def weekly(n, start=datetime(2019, 1, 7)):
    return [start + timedelta(weeks=i) for i in range(n)]


def hourly(n, start=datetime(2022, 5, 1)):
    return [start + timedelta(hours=i) for i in range(n)]


def seasonal_values(n, period, level=100.0, slope=0.5, amp=20.0):
    """Тренд плюс чистая сезонная волна — сезонность обязана обнаружиться."""
    return [
        level + slope * i + amp * math.sin(2 * math.pi * (i % period) / period)
        for i in range(n)
    ]


def trend_values(n, level=100.0, slope=0.7, noise=0.0, seed=17):
    rng = random.Random(seed)
    return [level + slope * i + (rng.gauss(0, noise) if noise else 0.0) for i in range(n)]


# --------------------------------------------------------------------------- #
# Определение шага
# --------------------------------------------------------------------------- #

class TestStepDetection(unittest.TestCase):

    def test_monthly_uneven_day_counts(self):
        """28/29/30/31 день — это один шаг 'месяц', а не четыре разных."""
        ts = monthly(48)
        p = profile(ts, trend_values(48))
        self.assertEqual(p.step_kind, "month")
        self.assertEqual(p.step_sql, "1 month")
        self.assertEqual(p.step_consistency, 1.0)
        self.assertEqual(p.coverage, 1.0)
        self.assertEqual(p.gap_count, 0)
        self.assertEqual(p.season_candidate, 12)

    def test_monthly_spans_leap_year(self):
        ts = monthly(30, start=datetime(2019, 11, 1))  # захватывает февраль 2020
        p = profile(ts, trend_values(30))
        self.assertEqual(p.step_kind, "month")
        self.assertEqual(p.step_consistency, 1.0)

    def test_daily(self):
        p = profile(daily(60), trend_values(60))
        self.assertEqual(p.step_kind, "day")
        self.assertEqual(p.step, timedelta(days=1))
        self.assertEqual(p.season_candidate, 7)

    def test_weekly(self):
        p = profile(weekly(60), trend_values(60))
        self.assertEqual(p.step_kind, "week")
        self.assertEqual(p.season_candidate, 52)

    def test_hourly(self):
        p = profile(hourly(100), trend_values(100))
        self.assertEqual(p.step_kind, "hour")
        self.assertEqual(p.season_candidate, 24)

    def test_quarterly(self):
        p = profile(quarterly(40), trend_values(40))
        self.assertEqual(p.step_kind, "quarter")
        self.assertEqual(p.step_sql, "3 months")
        self.assertEqual(p.step_consistency, 1.0)
        self.assertEqual(p.season_candidate, 4)

    def test_yearly_has_no_season_candidate(self):
        p = profile(yearly(25), trend_values(25))
        self.assertEqual(p.step_kind, "year")
        self.assertIsNone(p.season_candidate)
        self.assertIsNone(p.season)
        # Кандидата не было — значит и жалобы на ненайденную сезонность быть не должно
        self.assertNotIn(W_NO_SEASON, p.warnings)

    def test_fixed_non_calendar_step(self):
        """Шаг 'каждые два дня' регулярен, просто без сезонности."""
        ts = [datetime(2021, 1, 1) + timedelta(days=2 * i) for i in range(40)]
        p = profile(ts, trend_values(40))
        self.assertEqual(p.step_kind, "fixed")
        self.assertEqual(p.step, timedelta(days=2))
        self.assertEqual(p.step_sql, "172800 seconds")
        self.assertEqual(p.step_consistency, 1.0)
        self.assertEqual(p.coverage, 1.0)
        self.assertIsNone(p.season_candidate)

    def test_dst_transition_keeps_daily_step(self):
        """Сутки при переходе на летнее время — 23 часа, шаг остаётся 'day'.

        Метки строятся так, как их отдаёт psycopg для timestamptz: у каждого
        значения своё фиксированное смещение (-05:00 до перехода, -04:00 после).
        Это важно: если взять ZoneInfo и присвоить один и тот же объект tzinfo
        всем меткам, Python вычтет их по стенным часам, проигнорировав
        таймзону, и разность выйдет ровно 24 часа — DST в тесте не проявится,
        а в проде проявится.
        """
        est = timezone(timedelta(hours=-5))
        edt = timezone(timedelta(hours=-4))
        # DST в США в 2020 году начался 8 марта
        ts = [datetime(2020, 3, d, 12, 0, tzinfo=est) for d in range(1, 8)]
        ts += [datetime(2020, 3, d, 12, 0, tzinfo=edt) for d in range(8, 21)]

        raw = {(ts[i + 1] - ts[i]).total_seconds() for i in range(len(ts) - 1)}
        self.assertIn(82800.0, raw, "тест бессмысленен, если 23-часовых суток нет")

        p = profile(ts, trend_values(len(ts)))
        self.assertEqual(p.step_kind, "day")
        self.assertEqual(p.step_consistency, 1.0)
        self.assertEqual(p.coverage, 1.0)
        self.assertEqual(p.gap_count, 0)

    def test_dst_transition_in_hourly_data(self):
        """Часовой ряд через переход: пропущенного узла сетки быть не должно."""
        est = timezone(timedelta(hours=-5))
        edt = timezone(timedelta(hours=-4))
        ts = [datetime(2020, 3, 8, h, 0, tzinfo=est) for h in range(0, 2)]
        ts += [datetime(2020, 3, 8, h, 0, tzinfo=edt) for h in range(3, 24)]
        p = profile(ts, trend_values(len(ts)))
        self.assertEqual(p.step_kind, "hour")
        self.assertEqual(p.step_consistency, 1.0)
        self.assertEqual(p.gap_count, 0)

    def test_period_two_sawtooth_is_detected_as_m12(self):
        """Пила «через месяц» признаётся сезонностью m=12, и это не ошибка.

        12 кратно 2, поэтому автокорреляция первых разностей на лаге 12 у
        такого ряда равна ровно 1: ряд действительно повторяется с периодом
        12. Истинный период (2) профилировщик не ищет — кандидат берётся из
        шага, а не перебором лагов.
        """
        ts = monthly(48)
        y = [100 + 1.0 * i + (3.0 if i % 2 else -3.0) for i in range(48)]
        p = profile(ts, y)
        self.assertEqual(p.season, 12)
        self.assertAlmostEqual(p.season_acf, 1.0, places=9)
        self.assertEqual(p.season_source, "detected")

    def test_irregular_timestamps(self):
        rng = random.Random(3)
        t = datetime(2021, 1, 1)
        ts = [t]
        for _ in range(39):
            t = t + timedelta(days=rng.randint(1, 9))
            ts.append(t)
        p = profile(ts, trend_values(40))
        self.assertLess(p.step_consistency, 0.9)
        self.assertIn(W_IRREGULAR, p.warnings)

    def test_single_point_has_no_step(self):
        p = profile([datetime(2021, 1, 1)], [10.0])
        self.assertIsNone(p.step_kind)
        self.assertIsNone(p.step_consistency)
        self.assertEqual(p.ts_start, p.ts_end)

    def test_step_override_is_honoured_and_mismatch_surfaces(self):
        """Навязанный шаг применяется, но расхождение с данными видно."""
        p = profile(monthly(24), trend_values(24), step=timedelta(days=1))
        self.assertEqual(p.step_kind, "day")
        self.assertEqual(p.step, timedelta(days=1))
        self.assertEqual(p.step_consistency, 0.0)
        self.assertIn(W_IRREGULAR, p.warnings)


# --------------------------------------------------------------------------- #
# Сетка: пропуски и дубликаты
# --------------------------------------------------------------------------- #

class TestGrid(unittest.TestCase):

    def test_gaps_are_counted(self):
        ts = monthly(36)
        vals = trend_values(36)
        keep = [i for i in range(36) if i not in (5, 6, 20)]
        p = profile([ts[i] for i in keep], [vals[i] for i in keep])
        self.assertEqual(p.step_kind, "month")
        self.assertEqual(p.gap_count, 3)
        self.assertAlmostEqual(p.coverage, 33 / 36)
        self.assertIn(W_GAPS, p.warnings)

    def test_duplicates_are_counted_not_dropped(self):
        ts = monthly(24)
        p = profile(ts + [ts[3], ts[10]], trend_values(24) + [1.0, 2.0])
        self.assertEqual(p.n, 26)
        self.assertEqual(p.n_unique_ts, 24)
        self.assertEqual(p.duplicate_count, 2)
        self.assertEqual(p.n_model, 24)
        self.assertIn(W_DUPLICATES, p.warnings)
        # Дубликаты не должны ломать определение шага
        self.assertEqual(p.step_kind, "month")
        self.assertEqual(p.step_consistency, 1.0)

    def test_all_timestamps_identical_is_insufficient(self):
        """Три записи с одной датой — это одно наблюдение, а не три."""
        t = datetime(2021, 1, 1)
        p = profile([t, t, t], [1.0, 2.0, 3.0])
        self.assertEqual(p.n_effective, 3)
        self.assertEqual(p.n_model, 1)
        self.assertFalse(p.ok)
        self.assertIn(W_INSUFFICIENT, p.warnings)

    def test_unsorted_input_warns_and_matches_sorted(self):
        ts = monthly(36)
        vals = seasonal_values(36, 12)
        shuffled = list(zip(ts, vals))
        random.Random(5).shuffle(shuffled)

        p_shuf = profile([t for t, _ in shuffled], [v for _, v in shuffled])
        p_sorted = profile(ts, vals)

        self.assertIn(W_UNSORTED, p_shuf.warnings)
        self.assertNotIn(W_UNSORTED, p_sorted.warnings)
        for fld in ("step_kind", "season", "coverage", "gap_count",
                    "recommended_model", "recommended_horizon", "mean_y"):
            self.assertEqual(getattr(p_shuf, fld), getattr(p_sorted, fld), fld)

    def test_nulls_in_values(self):
        vals = trend_values(30)
        vals[4] = None
        vals[17] = None
        p = profile(monthly(30), vals)
        self.assertEqual(p.n, 30)
        self.assertEqual(p.n_effective, 28)
        self.assertEqual(p.null_count, 2)
        self.assertIn(W_NULLS, p.warnings)
        # Метки на месте, поэтому сетка полна: NULL — не пропуск сетки
        self.assertEqual(p.gap_count, 0)


# --------------------------------------------------------------------------- #
# Сезонность
# --------------------------------------------------------------------------- #

class TestSeasonality(unittest.TestCase):

    def test_monthly_seasonality_detected(self):
        p = profile(monthly(48), seasonal_values(48, 12))
        self.assertEqual(p.season, 12)
        self.assertEqual(p.season_source, "detected")
        self.assertGreater(p.season_acf, 0.5)
        self.assertNotIn(W_WEAK_SEASON, p.warnings)

    def test_weekly_pattern_in_daily_data(self):
        p = profile(daily(120), seasonal_values(120, 7))
        self.assertEqual(p.season, 7)
        self.assertEqual(p.season_source, "detected")

    def test_daily_cycle_in_hourly_data(self):
        p = profile(hourly(240), seasonal_values(240, 24))
        self.assertEqual(p.season, 24)

    def test_quarterly_seasonality_detected(self):
        p = profile(quarterly(40), seasonal_values(40, 4))
        self.assertEqual(p.season, 4)

    def test_annual_pattern_in_weekly_data(self):
        p = profile(weekly(156), seasonal_values(156, 52))
        self.assertEqual(p.season, 52)

    def test_pure_trend_has_no_seasonality(self):
        p = profile(monthly(48), trend_values(48))
        self.assertIsNone(p.season)
        self.assertIn(W_NO_SEASON, p.warnings)
        self.assertEqual(p.season_candidate, 12, "кандидат должен остаться в отчёте")

    def test_noisy_trend_has_no_seasonality(self):
        p = profile(monthly(60), trend_values(60, noise=8.0, seed=11))
        self.assertIsNone(p.season)
        self.assertIn(W_NO_SEASON, p.warnings)

    def test_random_walk_has_no_seasonality(self):
        rng = random.Random(23)
        vals, x = [], 100.0
        for _ in range(60):
            x += rng.gauss(0, 5)
            vals.append(x)
        p = profile(monthly(60), vals)
        self.assertIsNone(p.season)

    def test_short_history_blocks_seasonality(self):
        """Меньше двух полных циклов — сезонную модель не строим."""
        p = profile(monthly(18), seasonal_values(18, 12))
        self.assertIsNone(p.season)
        self.assertEqual(p.season_candidate, 12)
        self.assertIn(W_SHORT_HISTORY, p.warnings)
        self.assertNotIn(W_NO_SEASON, p.warnings, "это не 'нет сезонности', а 'мало данных'")

    def test_weak_seasonality_between_two_and_three_cycles(self):
        p = profile(monthly(30), seasonal_values(30, 12))
        self.assertEqual(p.season, 12)
        self.assertIn(W_WEAK_SEASON, p.warnings)

    def test_season_override(self):
        p = profile(monthly(48), trend_values(48), season=6)
        self.assertEqual(p.season, 6)
        self.assertEqual(p.season_source, "override")
        self.assertIn("ets_seasonal", p.feasible_models)

    def test_season_zero_forces_no_seasonality(self):
        p = profile(monthly(48), seasonal_values(48, 12), season=0)
        self.assertIsNone(p.season)
        self.assertEqual(p.season_source, "override")
        self.assertNotIn("ets_seasonal", p.feasible_models)

    def test_season_override_above_cap_is_clamped(self):
        p = profile(daily(1200), seasonal_values(1200, 7), season=365)
        self.assertEqual(p.season, MAX_SEASON)
        self.assertIn(W_SEASON_TOO_LONG, p.warnings)

    def test_gaps_do_not_break_season_detection(self):
        ts, vals = monthly(60), seasonal_values(60, 12)
        keep = [i for i in range(60) if i % 13 != 0]
        p = profile([ts[i] for i in keep], [vals[i] for i in keep])
        self.assertIn(W_GAPS, p.warnings)
        self.assertEqual(p.season, 12)


# --------------------------------------------------------------------------- #
# Статистика значений
# --------------------------------------------------------------------------- #

class TestValueStats(unittest.TestCase):

    def test_constant_series(self):
        p = profile(monthly(24), [7.0] * 24)
        self.assertTrue(p.is_constant)
        self.assertIn(W_CONSTANT, p.warnings)
        self.assertEqual(p.recommended_model, "naive")
        self.assertNotIn("ets", p.feasible_models)

    def test_all_zeros(self):
        p = profile(monthly(24), [0.0] * 24)
        self.assertTrue(p.is_constant)
        self.assertTrue(p.is_intermittent)
        self.assertEqual(p.zero_share, 1.0)
        self.assertEqual(p.recommended_model, "naive")

    def test_intermittent_series(self):
        vals = [0.0] * 24
        for i in (3, 9, 15, 21):
            vals[i] = 5.0
        p = profile(monthly(24), vals)
        self.assertTrue(p.is_intermittent)
        self.assertIn(W_INTERMITTENT, p.warnings)
        self.assertFalse(p.is_constant)

    def test_negative_values(self):
        p = profile(monthly(24), [i - 12.0 for i in range(24)])
        self.assertFalse(p.is_nonnegative)
        self.assertIn(W_NEGATIVE, p.warnings)

    def test_nonnegative_flag(self):
        p = profile(monthly(24), trend_values(24, level=5.0))
        self.assertTrue(p.is_nonnegative)
        self.assertNotIn(W_NEGATIVE, p.warnings)

    def test_stats_ignore_nulls(self):
        p = profile(monthly(5), [1.0, None, 3.0, None, 5.0])
        self.assertEqual(p.min_y, 1.0)
        self.assertEqual(p.max_y, 5.0)
        self.assertEqual(p.mean_y, 3.0)


# --------------------------------------------------------------------------- #
# Решающая таблица
# --------------------------------------------------------------------------- #

class TestDecisionTable(unittest.TestCase):

    def test_two_points_insufficient(self):
        p = profile(monthly(2), [1.0, 2.0])
        self.assertFalse(p.ok)
        self.assertIn(W_INSUFFICIENT, p.warnings)
        self.assertEqual(p.feasible_models, [])
        self.assertIsNone(p.recommended_model)
        self.assertEqual(p.recommended_horizon, 0)
        # Шаг при этом определяется — отчёт остаётся полезным
        self.assertEqual(p.step_kind, "month")

    def test_short_series_only_trivial_models(self):
        p = profile(monthly(6), trend_values(6))
        self.assertTrue(p.ok)
        self.assertIn(W_SHORT_HISTORY, p.warnings)
        self.assertEqual(p.feasible_models, ["naive", "drift"])
        self.assertEqual(p.recommended_model, "drift")

    def test_long_nonseasonal_gets_ets(self):
        p = profile(monthly(48), trend_values(48))
        self.assertEqual(p.recommended_model, "ets")
        self.assertIn("ets", p.feasible_models)
        self.assertNotIn("ets_seasonal", p.feasible_models)

    def test_long_seasonal_gets_ets_seasonal(self):
        p = profile(monthly(48), seasonal_values(48, 12))
        self.assertEqual(p.recommended_model, "ets_seasonal")
        self.assertEqual(
            p.feasible_models,
            ["naive", "drift", "seasonal_naive", "ets", "ets_seasonal"],
        )

    def test_intermittent_avoids_ets(self):
        vals = [0.0] * 48
        for i in range(0, 48, 12):
            vals[i] = 10.0
        p = profile(monthly(48), vals)
        self.assertTrue(p.is_intermittent)
        self.assertIn(p.recommended_model, {"naive", "seasonal_naive"})
        self.assertNotIn(p.recommended_model, {"ets", "ets_seasonal"})

    def test_horizon_equals_season_when_seasonal(self):
        p = profile(monthly(48), seasonal_values(48, 12))
        self.assertEqual(p.recommended_horizon, 12)

    def test_horizon_is_tenth_of_history_when_not_seasonal(self):
        p = profile(monthly(60), trend_values(60))
        self.assertEqual(p.recommended_horizon, 6)

    def test_horizon_never_exceeds_half_the_history(self):
        p = profile(monthly(24), trend_values(24), season=12)
        self.assertEqual(p.season, 12)
        self.assertEqual(p.recommended_horizon, 12)
        p = profile(monthly(20), trend_values(20), season=12)
        self.assertEqual(p.recommended_horizon, 10)

    def test_horizon_at_least_one(self):
        p = profile(monthly(4), trend_values(4))
        self.assertGreaterEqual(p.recommended_horizon, 1)

    def test_very_long_series_warns(self):
        n = 200
        p = profile(daily(n), trend_values(n), max_n=100)
        self.assertIn(W_TOO_LONG, p.warnings)
        self.assertTrue(p.ok, "предупреждение, а не отказ")


# --------------------------------------------------------------------------- #
# Качество сетки как ограничитель моделей
# --------------------------------------------------------------------------- #

class TestGridReliability(unittest.TestCase):
    """ETS требует равномерной сетки. Пока она не восстановлена, предлагать
    ETS нельзя — даже если сезонность формально нашлась."""

    def test_clean_series_grid_is_reliable(self):
        p = profile(monthly(48), seasonal_values(48, 12))
        self.assertTrue(p.grid_reliable)
        self.assertIn("ets_seasonal", p.feasible_models)

    def test_irregular_timestamps_block_ets(self):
        rng = random.Random(3)
        t, ts = datetime(2021, 1, 1), [datetime(2021, 1, 1)]
        for _ in range(59):
            t = t + timedelta(days=rng.randint(1, 9))
            ts.append(t)
        p = profile(ts, trend_values(60))
        self.assertIn(W_IRREGULAR, p.warnings)
        self.assertFalse(p.grid_reliable)
        self.assertEqual(p.feasible_models, ["naive", "drift"])
        self.assertEqual(p.recommended_model, "drift")

    def test_low_coverage_blocks_ets(self):
        """Три куска истории с провалами между ними: шаг месячный и ровный,
        но заполнено лишь 60% сетки."""
        ts, vals = monthly(100), seasonal_values(100, 12)
        keep = [i for i in range(100) if i < 20 or 40 <= i < 60 or 80 <= i]
        p = profile([ts[i] for i in keep], [vals[i] for i in keep])
        self.assertEqual(p.step_kind, "month")
        self.assertGreaterEqual(p.step_consistency, 0.9, "шаг ровный, дело в покрытии")
        self.assertAlmostEqual(p.coverage, 0.6)
        self.assertIn(W_LOW_COVERAGE, p.warnings)
        self.assertFalse(p.grid_reliable)
        self.assertNotIn("ets", p.feasible_models)
        self.assertNotIn("seasonal_naive", p.feasible_models)

    def test_regular_thinning_is_a_bigger_step_not_a_hole(self):
        """Каждый третий месяц — это квартальный ряд, а не месячный с дырами."""
        ts, vals = monthly(60), seasonal_values(60, 12)
        keep = [i for i in range(0, 60, 3)]
        p = profile([ts[i] for i in keep], [vals[i] for i in keep])
        self.assertEqual(p.step_kind, "quarter")
        self.assertEqual(p.coverage, 1.0)
        self.assertEqual(p.gap_count, 0)
        self.assertTrue(p.grid_reliable)
        self.assertEqual(p.season_candidate, 4)

    def test_few_gaps_keep_grid_reliable(self):
        ts, vals = monthly(60), seasonal_values(60, 12)
        keep = [i for i in range(60) if i not in (7, 8)]
        p = profile([ts[i] for i in keep], [vals[i] for i in keep])
        self.assertIn(W_GAPS, p.warnings)
        self.assertNotIn(W_LOW_COVERAGE, p.warnings)
        self.assertTrue(p.grid_reliable)
        self.assertIn("ets_seasonal", p.feasible_models)

    def test_intermittent_excludes_ets_from_feasible(self):
        vals = [10.0 if i % 11 == 0 else 0.0 for i in range(48)]
        p = profile(monthly(48), vals)
        self.assertTrue(p.is_intermittent)
        self.assertNotIn("ets", p.feasible_models)
        self.assertNotIn("ets_seasonal", p.feasible_models)
        self.assertEqual(p.recommended_model, "naive")

    def test_acf_stays_within_unit_interval(self):
        """С пропусками ковариация и дисперсия считаются по разным выборкам —
        это давало |acf| > 1."""
        ts, vals = monthly(60), seasonal_values(60, 12)
        for drop_mod in (13, 7, 5):
            keep = [i for i in range(60) if i % drop_mod != 0]
            p = profile([ts[i] for i in keep], [vals[i] for i in keep])
            if p.season_acf is not None:
                self.assertLessEqual(abs(p.season_acf), 1.0 + 1e-9,
                                     "drop_mod=%d -> acf=%s" % (drop_mod, p.season_acf))


# --------------------------------------------------------------------------- #
# Отказы на невосстановимом входе
# --------------------------------------------------------------------------- #

class TestErrors(unittest.TestCase):

    def test_length_mismatch(self):
        with self.assertRaises(ValueError):
            profile(monthly(5), [1.0, 2.0])

    def test_empty_input(self):
        with self.assertRaises(ValueError):
            profile([], [])

    def test_null_timestamp(self):
        ts = monthly(5)
        ts[2] = None
        with self.assertRaises(ValueError):
            profile(ts, trend_values(5))

    def test_mixed_timezone_awareness(self):
        ts = [
            datetime(2021, 1, 1, tzinfo=timezone.utc),
            datetime(2021, 1, 2),
            datetime(2021, 1, 3, tzinfo=timezone.utc),
        ]
        with self.assertRaises(ValueError):
            profile(ts, [1.0, 2.0, 3.0])

    def test_bad_timestamp_type(self):
        with self.assertRaises(ValueError):
            profile(["2021-01-01", "2021-02-01", "2021-03-01"], [1.0, 2.0, 3.0])


# --------------------------------------------------------------------------- #
# Прочее
# --------------------------------------------------------------------------- #

class TestMisc(unittest.TestCase):

    def test_date_objects_accepted(self):
        ts = [date(2021, 1, 1) + timedelta(days=i) for i in range(40)]
        p = profile(ts, seasonal_values(40, 7))
        self.assertEqual(p.step_kind, "day")
        self.assertEqual(p.season, 7)

    def test_timezone_aware_utc(self):
        ts = [datetime(2021, 1, 1, tzinfo=timezone.utc) + timedelta(days=i) for i in range(40)]
        p = profile(ts, seasonal_values(40, 7))
        self.assertEqual(p.step_kind, "day")
        self.assertEqual(p.season, 7)

    def test_to_dict_is_flat_and_complete(self):
        p = profile(monthly(48), seasonal_values(48, 12))
        d = p.to_dict()
        for key in ("n", "n_model", "step_sql", "season", "season_acf",
                    "recommended_model", "recommended_horizon", "warnings"):
            self.assertIn(key, d)
        self.assertIsInstance(d["warnings"], list)
        self.assertIsInstance(d["feasible_models"], list)

    def test_profile_is_deterministic(self):
        ts, vals = monthly(48), seasonal_values(48, 12)
        self.assertEqual(profile(ts, vals).to_dict(), profile(ts, vals).to_dict())

    def test_int_values_accepted(self):
        p = profile(monthly(24), [int(v) for v in trend_values(24)])
        self.assertTrue(p.ok)

    def test_no_numpy_dependency(self):
        """Модуль обязан импортироваться без сторонних пакетов."""
        import forecast_core.profiler as mod
        with open(mod.__file__, encoding="utf-8") as fh:
            src = fh.read()
        for banned in ("import numpy", "import pandas", "import scipy", "statsmodels"):
            self.assertNotIn(banned, src)


if __name__ == "__main__":
    unittest.main(verbosity=2)
