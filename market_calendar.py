"""
Deterministic NYSE / US equity & options exchange calendar.
Covers all standard NYSE holidays, weekend observation rules, Good Friday,
and scheduled 13:00 ET early-close sessions (Black Friday, Christmas Eve, July 3).
"""
import datetime
import functools
from typing import Optional
import zoneinfo

NY_TZ = zoneinfo.ZoneInfo("America/New_York")
REGULAR_OPEN = datetime.time(9, 30)
REGULAR_CLOSE = datetime.time(16, 0)
EARLY_CLOSE = datetime.time(13, 0)


def ny_now() -> datetime.datetime:
    return datetime.datetime.now(NY_TZ)


def ny_today() -> datetime.date:
    return ny_now().date()


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> datetime.date:
    """Returns the n-th occurrence (1-based) of `weekday` (0=Mon..6=Sun) in (year, month)."""
    first = datetime.date(year, month, 1)
    offset = (weekday - first.weekday()) % 7
    return first + datetime.timedelta(days=offset + 7 * (n - 1))


def _last_weekday(year: int, month: int, weekday: int) -> datetime.date:
    """Returns the last occurrence of `weekday` (0=Mon..6=Sun) in (year, month)."""
    if month == 12:
        next_first = datetime.date(year + 1, 1, 1)
    else:
        next_first = datetime.date(year, month + 1, 1)
    last = next_first - datetime.timedelta(days=1)
    offset = (last.weekday() - weekday) % 7
    return last - datetime.timedelta(days=offset)


def _easter_sunday(year: int) -> datetime.date:
    """Anonymous Gregorian (Meeus/Jones/Butcher) algorithm for Easter Sunday."""
    a = year % 19
    b = year // 100
    c = year % 100
    d = b // 4
    e = b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i = c // 4
    k = c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = ((h + l - 7 * m + 114) % 31) + 1
    return datetime.date(year, month, day)


def _observed(d: datetime.date, *, observe_saturday_on_friday: bool = True) -> Optional[datetime.date]:
    if d.weekday() == 5:  # Saturday
        return (d - datetime.timedelta(days=1)) if observe_saturday_on_friday else None
    if d.weekday() == 6:  # Sunday
        return d + datetime.timedelta(days=1)
    return d


@functools.lru_cache(maxsize=64)
def nyse_holidays(year: int) -> frozenset:
    """Returns the set of NYSE full-day holiday dates falling in calendar `year`."""
    holidays = set()

    # 1. New Year's Day (NYSE Rule 7.2: Sunday observed Jan 2; Saturday NOT observed Dec 31)
    nyd = _observed(datetime.date(year, 1, 1), observe_saturday_on_friday=False)
    if nyd is not None:
        holidays.add(nyd)

    # 2. Martin Luther King, Jr. Day (3rd Monday in January, observed by NYSE since 1998)
    if year >= 1998:
        holidays.add(_nth_weekday(year, 1, 0, 3))

    # 3. Washington's Birthday / Presidents' Day (3rd Monday in February)
    holidays.add(_nth_weekday(year, 2, 0, 3))

    # 4. Good Friday (2 days before Easter Sunday)
    holidays.add(_easter_sunday(year) - datetime.timedelta(days=2))

    # 5. Memorial Day (last Monday in May)
    holidays.add(_last_weekday(year, 5, 0))

    # 6. Juneteenth National Independence Day (June 19, observed by NYSE since 2022)
    if year >= 2022:
        juneteenth = _observed(datetime.date(year, 6, 19))
        if juneteenth is not None:
            holidays.add(juneteenth)

    # 7. Independence Day (July 4)
    july4 = _observed(datetime.date(year, 7, 4))
    if july4 is not None:
        holidays.add(july4)

    # 8. Labor Day (1st Monday in September)
    holidays.add(_nth_weekday(year, 9, 0, 1))

    # 9. Thanksgiving Day (4th Thursday in November)
    holidays.add(_nth_weekday(year, 11, 3, 4))

    # 10. Christmas Day (December 25)
    xmas = _observed(datetime.date(year, 12, 25))
    if xmas is not None:
        holidays.add(xmas)

    return frozenset(holidays)


@functools.lru_cache(maxsize=64)
def nyse_early_closes(year: int) -> frozenset:
    """Returns scheduled NYSE 13:00 ET early-close dates in `year`."""
    hols = nyse_holidays(year)
    early = set()

    # Day after Thanksgiving (Black Friday)
    black_friday = _nth_weekday(year, 11, 3, 4) + datetime.timedelta(days=1)
    if black_friday not in hols:
        early.add(black_friday)

    # July 3 when July 3 is a weekday and not already the observed Independence Day holiday
    july3 = datetime.date(year, 7, 3)
    if july3.weekday() < 5 and july3 not in hols:
        early.add(july3)

    # Christmas Eve (Dec 24) when Mon-Thu and not a full holiday
    dec24 = datetime.date(year, 12, 24)
    if dec24.weekday() < 4 and dec24 not in hols:
        early.add(dec24)

    return frozenset(early)


def is_nyse_holiday(d: datetime.date) -> bool:
    if isinstance(d, datetime.datetime):
        d = d.astimezone(NY_TZ).date() if d.tzinfo else d.date()
    return d in nyse_holidays(d.year)


def is_nyse_trading_day(d: datetime.date) -> bool:
    if isinstance(d, datetime.datetime):
        d = d.astimezone(NY_TZ).date() if d.tzinfo else d.date()
    return d.weekday() < 5 and d not in nyse_holidays(d.year)


def nyse_session_close_time(d: datetime.date) -> Optional[datetime.time]:
    """Returns None on weekends/holidays, 13:00 on early-close sessions, or 16:00 otherwise."""
    if isinstance(d, datetime.datetime):
        d = d.astimezone(NY_TZ).date() if d.tzinfo else d.date()
    if not is_nyse_trading_day(d):
        return None
    if d in nyse_early_closes(d.year):
        return EARLY_CLOSE
    return REGULAR_CLOSE


def is_nyse_regular_session(dt_ny: datetime.datetime) -> bool:
    if dt_ny.tzinfo is not None:
        dt_ny = dt_ny.astimezone(NY_TZ)
    close_t = nyse_session_close_time(dt_ny.date())
    if close_t is None:
        return False
    return REGULAR_OPEN <= dt_ny.time() < close_t


def nyse_sessions_window_start(today: datetime.date, sessions: int = 5) -> datetime.date:
    """
    Returns the earliest calendar date of a rolling `sessions`-NYSE-trading-day window
    ending on `today` (inclusive when `today` is a trading day).
    """
    if isinstance(today, datetime.datetime):
        today = today.astimezone(NY_TZ).date() if today.tzinfo else today.date()
    sessions = max(1, int(sessions))
    day = today
    counted = 0
    while True:
        if is_nyse_trading_day(day):
            counted += 1
            if counted >= sessions:
                return day
        day -= datetime.timedelta(days=1)
