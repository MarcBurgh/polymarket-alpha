"""Transaction-cost model.

The bid/ask spread is paid implicitly by filling buys at the ask and sells at
the bid (see ``backtest``); this module only models broker commissions.
"""
from __future__ import annotations

from . import config as cfg


def ibkr_commission(shares: int, price: float) -> float:
    """Interactive Brokers Pro tiered commission for one order.

    ``per_share * shares``, at least ``IBKR_MIN_PER_ORDER``, at most
    ``IBKR_MAX_PCT_NOTIONAL`` of the order notional. Charged on entry and exit.
    """
    if shares <= 0:
        return 0.0
    fee = max(cfg.IBKR_PER_SHARE * shares, cfg.IBKR_MIN_PER_ORDER)
    return min(fee, cfg.IBKR_MAX_PCT_NOTIONAL * shares * price)
