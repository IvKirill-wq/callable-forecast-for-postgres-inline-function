"""
Тесты ресемплера. Только unittest из стандартной библиотеки:

    cd /path/to/forecast_SP && python3 -m unittest discover -v

Набор построен вокруг того, что ресемплер обязан не испортить: календарную
привязку метки (первое число, последнее число, день недели, время суток),
границы сетки при NULL-ах в хвостах и соответствие нарезки профилировщику.
"""

import calendar
import math
import unittest
from datetime import date, datetime, timedelta, timezone

from forecast_core import profile, resample
from forecast_core.resample import (
    W_COLLAPSED,
    W_FILLED,
    W_GAPS_REMAIN,
    W_NO_GRID,
)


# --------------------------------------------------------------------------- #
# Генераторы рядов
# --------------------------------------------------------------------------- #

def add_months(d: datetime, k: int) -> datetime:
    total = (d.year * 12 + d.month - 1) + k
    return d.replace(year=total // 12, month=total % 12 + 1)


def monthly(n, start=datetime(2019, 1, 1)):
    return [add_months(start, i) for i in range(n)]


def month_end(n, start=datetime(2019, 1, 31)):
    """Ряд, размеченный последним числом месяца: 31.01, 28.02, 31.03, ..."""
    out = []
    for i in range(n):
        total = (start.year * 12 + start.month - 1) + i
        year, month = total // 12, total % 12 + 1
        out.append(start.replace(year=year, month=month, day=calendar.monthrange(year, month)[1]))
    return out


def daily(n, start=datetime(2021, 1, 1)):
    return [start + timedelta(days=i) for i in range(n)]


def weekly(n, start=datetime(2019, 1, 7)):   # понедельник
    return [start + timedelta(weeks=i) for i in range(n)]


def hourly(n, start=datetime(2022, 5, 1)):
    return [start + timedelta(hours=i) for i in range(n)]


def quarterly(n, start=datetime(2015, 1, 1)):
    return [add_months(start, 3 * i) for i in range(n)]


def yearly(n, start=datetime(2000, 1, 1)):
    return [start.replace(year=start.year + i) for i in range(n)]


def vals(n, level=100.0, slope=1.0):
    return [level + slope * i for i in range(n)]


def seasonal_vals(n, period=12, level=100.0, slope=0.5, amp=20.0):
    return [
        level + slope * i + amp * math.sin(2 * math.pi * (i % period) / period)
        for i in range(n)
    ]


def drop(seq, idx):
    return [x for i, x in enumerate(seq) if i not in idx]


# --------------------------------------------------------------------------- #
# Ряд без дыр: ресемплер обязан вернуть то же, что получил
# --------------------------------------------------------------------------- #

class TestCleanSeries(unittest.TestCase):

    def test_monthly_unchanged(self):
        ts, y = monthly(48), vals(48)
        s = resample(ts, y)
        self.assertEqual(s.ts, ts)
        self.assertEqual(s.y, y)
        self.assertEqual(len(s), 48)
        self.assertTrue(s.complete)
        self.assertEqual(s.filled, [])
        self.assertEqual(s.collapsed, 0)
        self.assertEqual(s.warnings, [])

    def test_step_fields_come_from_profile(self):
        s = resample(monthly(48), seasonal_vals(48))
        self.assertEqual(s.step_kind, "month")
        self.assertEqual(s.step_sql, "1 month")
        self.assertEqual(s.season, 12)
        self.assertIsNotNone(s.profile)
        self.assertEqual(s.profile.step_kind, "month")

    def test_season_stays_none_on_trend_only_series(self):
        """Сезон переносится из профиля как есть: на линейном ряде его нет."""
        s = resample(monthly(48), vals(48))
        self.assertIsNone(s.season)

    def test_daily_and_hourly_unchanged(self):
        for gen in (daily, hourly):
            ts, y = gen(60), vals(60)
            s = resample(ts, y)
            self.assertEqual(s.ts, ts, gen.__name__)
            self.assertEqual(s.y, y, gen.__name__)

    def test_unsorted_input_comes_back_sorted(self):
        ts, y = monthly(12), vals(12)
        mixed = list(zip(ts, y))
        mixed = mixed[6:] + mixed[:6]
        s = resample([t for t, _ in mixed], [v for _, v in mixed])
        self.assertEqual(s.ts, ts)
        self.assertEqual(s.y, y)

    def test_date_objects_accepted(self):
        ts = [date(2019, 1, 1), date(2019, 2, 1), date(2019, 3, 1), date(2019, 4, 1)]
        s = resample(ts, vals(4))
        self.assertEqual(s.ts[0], datetime(2019, 1, 1))
        self.assertTrue(all(isinstance(t, datetime) for t in s.ts))

    def test_existing_profile_is_reused(self):
        ts, y = monthly(24), vals(24)
        p = profile(ts, y)
        s = resample(ts, y, prof=p)
        self.assertIs(s.profile, p)

    def test_season_override_passes_through(self):
        s = resample(monthly(48), vals(48), season=6)
        self.assertEqual(s.season, 6)
        self.assertEqual(s.profile.season_source, "override")


# --------------------------------------------------------------------------- #
# Дыры в сетке и политики заполнения
# --------------------------------------------------------------------------- #

class TestGapPolicies(unittest.TestCase):

    GAPS = (5, 6, 20)

    def series_with_gaps(self):
        ts, y = monthly(48), vals(48)
        return drop(ts, self.GAPS), drop(y, self.GAPS)

    def test_grid_is_restored_to_full_span(self):
        ts, y = self.series_with_gaps()
        s = resample(ts, y)
        self.assertEqual(len(s), 48, "сетка должна быть натянута на весь пролёт")
        self.assertEqual(s.ts, monthly(48), "восстановленные метки должны лечь в календарь")

    def test_null_policy_leaves_holes(self):
        ts, y = self.series_with_gaps()
        s = resample(ts, y, gap_policy="null")
        self.assertEqual([i for i, v in enumerate(s.y) if v is None], list(self.GAPS))
        self.assertEqual(s.filled, [])
        self.assertFalse(s.complete)
        self.assertIn(W_GAPS_REMAIN, s.warnings)
        self.assertNotIn(W_FILLED, s.warnings)

    def test_zero_policy(self):
        ts, y = self.series_with_gaps()
        s = resample(ts, y, gap_policy="zero")
        self.assertTrue(s.complete)
        self.assertEqual(s.filled, list(self.GAPS))
        self.assertEqual([s.y[i] for i in self.GAPS], [0.0, 0.0, 0.0])
        self.assertIn(W_FILLED, s.warnings)
        self.assertNotIn(W_GAPS_REMAIN, s.warnings)

    def test_locf_policy_carries_last_known(self):
        ts, y = self.series_with_gaps()
        s = resample(ts, y, gap_policy="locf")
        self.assertTrue(s.complete)
        # узел 4 наблюдался, 5 и 6 — нет: оба получают значение узла 4
        self.assertEqual(s.y[5], s.y[4])
        self.assertEqual(s.y[6], s.y[4])
        self.assertEqual(s.y[20], s.y[19])

    def test_interpolate_policy_is_linear(self):
        """Дыра в два узла подряд: оба узла получают значения с линии."""
        ts, y = monthly(12), vals(12, level=10.0, slope=10.0)
        s = resample(drop(ts, (4, 5)), drop(y, (4, 5)), gap_policy="interpolate")
        self.assertEqual(s.filled, [4, 5])
        self.assertEqual(s.y, y)

    def test_interpolate_matches_linear_series_exactly(self):
        ts, y = self.series_with_gaps()
        s = resample(ts, y, gap_policy="interpolate")
        # ряд ровно линейный, значит интерполяция обязана восстановить его точно
        for i in self.GAPS:
            self.assertAlmostEqual(s.y[i], 100.0 + i, places=9)

    def test_nulls_in_values_become_gaps(self):
        ts, y = monthly(12), vals(12)
        y[4] = None
        s = resample(ts, y, gap_policy="zero")
        self.assertEqual(s.filled, [4])
        self.assertEqual(s.y[4], 0.0)
        self.assertEqual(len(s), 12)

    def test_grid_starts_at_first_observed_value(self):
        """NULL-ы в хвостах обрезаются, а не превращаются в дыры под заполнение."""
        ts, y = monthly(10), vals(10)
        y[0] = y[1] = y[9] = None
        s = resample(ts, y, gap_policy="zero")
        self.assertEqual(len(s), 7)
        self.assertEqual(s.ts[0], datetime(2019, 3, 1))
        self.assertEqual(s.ts[-1], datetime(2019, 9, 1))
        self.assertEqual(s.filled, [])


# --------------------------------------------------------------------------- #
# Дубликаты
# --------------------------------------------------------------------------- #

class TestDupPolicies(unittest.TestCase):

    TS = [
        datetime(2019, 1, 1), datetime(2019, 1, 1), datetime(2019, 1, 1),
        datetime(2019, 2, 1), datetime(2019, 3, 1),
    ]
    Y = [1.0, 2.0, 3.0, 10.0, 20.0]

    def test_each_policy(self):
        expected = {
            "mean": 2.0,
            "sum": 6.0,
            "last": 3.0,
            "first": 1.0,
            "max": 3.0,
        }
        for policy, first_node in expected.items():
            s = resample(self.TS, self.Y, dup_policy=policy)
            self.assertEqual(len(s), 3, policy)
            self.assertEqual(s.y[0], first_node, policy)
            self.assertEqual(s.y[1:], [10.0, 20.0], policy)

    def test_collapsed_is_counted_and_warned(self):
        s = resample(self.TS, self.Y)
        self.assertEqual(s.collapsed, 2)
        self.assertIn(W_COLLAPSED, s.warnings)

    def test_no_duplicates_no_warning(self):
        s = resample(monthly(12), vals(12))
        self.assertEqual(s.collapsed, 0)
        self.assertNotIn(W_COLLAPSED, s.warnings)

    def test_node_keeps_first_observed_label(self):
        """Две записи в одном месяце с разными датами — один узел.

        Метка узла остаётся первой наблюдённой (10-е), вторая запись (20-е)
        схлопывается в неё. Ряд взят длинным, чтобы модальным шагом остался
        месяц: на четырёх точках им оказались бы «10 дней».
        """
        ts, y = monthly(24, start=datetime(2019, 1, 10)), vals(24)
        ts = ts + [datetime(2019, 1, 20, 18, 0)]
        y = y + [5.0]
        s = resample(ts, y, dup_policy="sum")
        self.assertEqual(s.step_kind, "month")
        self.assertEqual(len(s), 24)
        self.assertEqual(s.ts[0], datetime(2019, 1, 10))
        self.assertEqual(s.y[0], 105.0)
        self.assertEqual(s.collapsed, 1)


# --------------------------------------------------------------------------- #
# Календарная привязка восстановленных и будущих меток
# --------------------------------------------------------------------------- #

class TestCalendarAnchor(unittest.TestCase):

    def test_month_end_convention_is_preserved_in_gap(self):
        ts, y = month_end(24), vals(24)
        s = resample(drop(ts, (5,)), drop(y, (5,)), gap_policy="locf")
        self.assertEqual(len(s), 24)
        self.assertEqual(s.ts[5], datetime(2019, 6, 30), "июнь обязан закрыться 30-м")
        self.assertEqual(s.ts, ts)

    def test_month_end_convention_is_preserved_in_future(self):
        ts, y = month_end(24), vals(24)          # последняя метка 31.12.2020
        s = resample(ts, y)
        self.assertEqual(s.ts[-1], datetime(2020, 12, 31))
        self.assertEqual(
            s.future_ts(3),
            [datetime(2021, 1, 31), datetime(2021, 2, 28), datetime(2021, 3, 31)],
        )

    def test_mid_month_day_is_preserved(self):
        ts, y = monthly(24, start=datetime(2019, 1, 15)), vals(24)
        s = resample(drop(ts, (3,)), drop(y, (3,)), gap_policy="zero")
        self.assertEqual(s.ts[3], datetime(2019, 4, 15))
        self.assertEqual(s.future_ts(2), [datetime(2021, 1, 15), datetime(2021, 2, 15)])

    def test_day_31_clamps_but_does_not_drift(self):
        """31-е в коротком месяце зажимается, но следующий месяц снова 31-й.

        Отсчёт всегда от опорной метки, поэтому ошибка не накапливается —
        в отличие от наивного «прибавить 30 дней».
        """
        s = resample([datetime(2019, 1, 31), datetime(2019, 2, 28)], [1.0, 2.0])
        self.assertEqual(
            s.future_ts(4),
            [
                datetime(2019, 3, 31),
                datetime(2019, 4, 30),   # зажато
                datetime(2019, 5, 31),   # и снова 31-е
                datetime(2019, 6, 30),
            ],
        )

    def test_time_of_day_is_preserved(self):
        ts, y = monthly(12, start=datetime(2019, 1, 1, 23, 45)), vals(12)
        s = resample(drop(ts, (4,)), drop(y, (4,)), gap_policy="zero")
        self.assertEqual(s.ts[4], datetime(2019, 5, 1, 23, 45))
        self.assertEqual(s.future_ts(1), [datetime(2020, 1, 1, 23, 45)])

    def test_weekday_is_preserved(self):
        ts, y = weekly(30), vals(30)
        s = resample(drop(ts, (7,)), drop(y, (7,)), gap_policy="locf")
        self.assertEqual(len(s), 30)
        self.assertEqual(s.ts, ts)
        future = s.future_ts(3)
        self.assertTrue(all(t.weekday() == 0 for t in future), future)
        self.assertEqual(future[0] - s.ts[-1], timedelta(weeks=1))

    def test_quarterly_future(self):
        s = resample(quarterly(16), vals(16))
        self.assertEqual(s.step_kind, "quarter")
        self.assertEqual(s.ts[-1], datetime(2018, 10, 1))
        self.assertEqual(s.future_ts(2), [datetime(2019, 1, 1), datetime(2019, 4, 1)])

    def test_yearly_future(self):
        s = resample(yearly(10), vals(10))
        self.assertEqual(s.step_kind, "year")
        self.assertEqual(s.future_ts(2), [datetime(2010, 1, 1), datetime(2011, 1, 1)])

    def test_hourly_future(self):
        s = resample(hourly(30), vals(30))
        self.assertEqual(s.ts[-1], datetime(2022, 5, 2, 5, 0))
        self.assertEqual(s.future_ts(2), [datetime(2022, 5, 2, 6, 0), datetime(2022, 5, 2, 7, 0)])

    def test_future_ts_zero_and_negative(self):
        s = resample(monthly(12), vals(12))
        self.assertEqual(s.future_ts(0), [])
        with self.assertRaises(ValueError):
            s.future_ts(-1)

    def test_timezone_is_carried_into_future(self):
        ts = [datetime(2021, 1, 1, tzinfo=timezone.utc) + timedelta(days=i) for i in range(40)]
        s = resample(ts, vals(40))
        future = s.future_ts(2)
        self.assertEqual(future[0], datetime(2021, 2, 10, tzinfo=timezone.utc))
        self.assertTrue(all(t.tzinfo is not None for t in future))

    def test_dst_gap_lands_on_right_calendar_date(self):
        """Дыра в суточном ряду через переход на летнее время.

        Метки приходят так, как их отдаёт psycopg для timestamptz: своё
        фиксированное смещение у каждого значения. Восстановленная метка
        сохраняет смещение опорной (базы данных часовых поясов в stdlib для
        этого нет), но попасть обязана в нужную календарную дату — именно по
        дате профилировщик нумерует узлы.
        """
        est = timezone(timedelta(hours=-5))
        edt = timezone(timedelta(hours=-4))
        ts = [datetime(2020, 3, d, 12, 0, tzinfo=est) for d in range(1, 8)]
        ts += [datetime(2020, 3, d, 12, 0, tzinfo=edt) for d in range(9, 21)]  # 8-е пропущено
        s = resample(ts, vals(len(ts)), gap_policy="locf")

        self.assertEqual(len(s), 20)
        self.assertEqual(s.filled, [7])
        self.assertEqual(s.ts[7].date(), date(2020, 3, 8))
        self.assertEqual([t.date() for t in s.ts], [date(2020, 3, d) for d in range(1, 21)])


# --------------------------------------------------------------------------- #
# Ряды, из которых сетки не выходит
# --------------------------------------------------------------------------- #

class TestNoGrid(unittest.TestCase):

    def test_single_point(self):
        s = resample([datetime(2021, 1, 1)], [42.0])
        self.assertIn(W_NO_GRID, s.warnings)
        self.assertEqual(s.ts, [datetime(2021, 1, 1)])
        self.assertEqual(s.y, [42.0])
        self.assertIsNone(s.step_kind)
        with self.assertRaises(ValueError):
            s.future_ts(1)

    def test_all_values_null(self):
        s = resample(monthly(10), [None] * 10)
        self.assertIn(W_NO_GRID, s.warnings)
        self.assertEqual(s.ts, [])
        self.assertEqual(s.y, [])

    def test_irregular_timestamps_still_produce_a_grid(self):
        """Нерегулярные метки — не повод отказывать: сетка строится по модальному
        шагу, а о недоверии к ней сообщает профиль."""
        ts = [datetime(2021, 1, 1) + timedelta(days=d) for d in (0, 3, 4, 11, 12, 19, 25, 26)]
        s = resample(ts, vals(8), gap_policy="null")
        self.assertEqual(s.step_kind, "day")
        self.assertEqual(len(s), 27)
        self.assertFalse(s.profile.grid_reliable)
        self.assertIn(W_GAPS_REMAIN, s.warnings)


# --------------------------------------------------------------------------- #
# Контракт
# --------------------------------------------------------------------------- #

class TestContract(unittest.TestCase):

    def test_unknown_policies_raise(self):
        with self.assertRaises(ValueError):
            resample(monthly(12), vals(12), gap_policy="magic")
        with self.assertRaises(ValueError):
            resample(monthly(12), vals(12), dup_policy="median")

    def test_values_raises_while_grid_incomplete(self):
        ts, y = monthly(24), vals(24)
        s = resample(drop(ts, (5,)), drop(y, (5,)), gap_policy="null")
        with self.assertRaises(ValueError):
            s.values
        filled = resample(drop(ts, (5,)), drop(y, (5,)), gap_policy="zero")
        self.assertEqual(len(filled.values), 24)

    def test_profile_describes_input_not_output(self):
        """Профиль остаётся отчётом об исходных данных: по нему видно, что
        сетку пришлось починить, и сколько именно."""
        ts, y = monthly(48), vals(48)
        s = resample(drop(ts, (5, 6, 20)), drop(y, (5, 6, 20)), gap_policy="zero")
        self.assertEqual(s.profile.gap_count, 3)
        self.assertLess(s.profile.coverage, 1.0)
        self.assertTrue(s.complete)

    def test_rows_and_to_dict(self):
        s = resample(monthly(12), vals(12))
        self.assertEqual(s.rows()[0], (datetime(2019, 1, 1), 100.0))
        d = s.to_dict()
        self.assertEqual(d["n"], 12)
        self.assertEqual(d["step_sql"], "1 month")
        self.assertEqual(d["gap_policy"], "null")
        self.assertTrue(d["complete"])

    def test_length_invariants(self):
        for gen in (monthly, daily, weekly, hourly, quarterly):
            ts, y = gen(40), vals(40)
            s = resample(drop(ts, (3, 11)), drop(y, (3, 11)), gap_policy="zero")
            self.assertEqual(len(s.ts), len(s.y), gen.__name__)
            self.assertEqual(len(s), 40, gen.__name__)
            self.assertEqual(s.ts, sorted(s.ts), gen.__name__)


if __name__ == "__main__":
    unittest.main()
