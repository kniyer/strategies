#!/usr/bin/env python3
"""
================================================================================
IRON CONDOR CALCULATOR FOR IV CRUSH FARMING
================================================================================

Author: K. Iyer (Math & Markets)
Date: January 2026
Version: 1.0

Description:
    Calculates optimal iron condor strikes and wings for short-dated
    (2-7 DTE) options using three methodologies:
    1. Delta-based strike selection (Greek-aware)
    2. Standard deviation approach (volatility-scaled)
    3. Fixed percentage method (simple execution)

    Designed for the "Eventless IV Crush Farming" strategy where we
    sell iron condors on stocks with elevated IV (rank >60%) but no
    near-term catalysts, profiting from IV decay and time decay.

Usage:
    python iron_condor_standalone.py

    The calculator will:
    - Fetch live stock prices (if yfinance available)
    - Estimate IV from historical volatility
    - Calculate iron condors using all 3 methods
    - Recommend best method based on expected value
    - Provide complete deployment checklist

Requirements:
    - Python 3.7+
    - numpy
    - scipy
    - yfinance (optional, for live prices)

License:
    Free for personal and commercial use.
    Attribution appreciated but not required.

================================================================================
"""

import numpy as np
from scipy.stats import norm
from datetime import datetime, timedelta
from dataclasses import dataclass
from typing import Optional, Tuple

try:
    import yfinance as yf
    YFINANCE_AVAILABLE = True
except ImportError:
    YFINANCE_AVAILABLE = False
    print("Note: yfinance not available. Manual price input required.")


# ============================================================================
# DATA STRUCTURES
# ============================================================================

@dataclass
class IronCondorStructure:
    """Complete iron condor specification with all strikes, pricing, and P&L"""
    ticker: str
    current_price: float
    expiration: str
    dte: int

    # Strikes (from bottom to top)
    long_put_strike: float
    short_put_strike: float
    short_call_strike: float
    long_call_strike: float

    # Option pricing
    long_put_price: float
    short_put_price: float
    short_call_price: float
    long_call_price: float

    # Greeks
    short_put_delta: float
    short_call_delta: float

    # Profit & Loss
    net_credit: float
    max_profit: float
    max_loss: float
    breakeven_lower: float
    breakeven_upper: float

    # Risk metrics
    risk_reward_ratio: float
    profit_zone_width: float
    profit_zone_pct: float
    pop: float  # Probability of profit


# ============================================================================
# BLACK-SCHOLES OPTION PRICING
# ============================================================================

def black_scholes_call(S, K, T, r, sigma):
    """
    Black-Scholes European call option pricing

    Args:
        S: Current stock price
        K: Strike price
        T: Time to expiration (years)
        r: Risk-free rate
        sigma: Implied volatility (annualized)

    Returns:
        Call option price
    """
    if T <= 0:
        return max(S - K, 0)

    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    call_price = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    return call_price


def black_scholes_put(S, K, T, r, sigma):
    """
    Black-Scholes European put option pricing

    Args:
        S: Current stock price
        K: Strike price
        T: Time to expiration (years)
        r: Risk-free rate
        sigma: Implied volatility (annualized)

    Returns:
        Put option price
    """
    if T <= 0:
        return max(K - S, 0)

    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    put_price = K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)
    return put_price


def option_delta(S, K, T, r, sigma, option_type='call'):
    """
    Calculate option delta

    Args:
        S: Current stock price
        K: Strike price
        T: Time to expiration (years)
        r: Risk-free rate
        sigma: Implied volatility
        option_type: 'call' or 'put'

    Returns:
        Option delta (-1 to 1)
    """
    if T <= 0:
        if option_type == 'call':
            return 1.0 if S > K else 0.0
        else:
            return -1.0 if S < K else 0.0

    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))

    if option_type == 'call':
        return norm.cdf(d1)
    else:
        return norm.cdf(d1) - 1


# ============================================================================
# STRIKE SELECTION ALGORITHMS
# ============================================================================

def find_strike_by_delta(S, T, r, sigma, target_delta, option_type='call'):
    """
    Find strike price that yields a target delta

    Uses binary search to find strike K such that delta(K) ≈ target_delta

    Args:
        S: Current stock price
        T: Time to expiration (years)
        r: Risk-free rate
        sigma: Implied volatility
        target_delta: Desired delta (e.g., 0.20 for 20-delta call)
        option_type: 'call' or 'put'

    Returns:
        Strike price
    """
    if T <= 0:
        return S

    # Set search bounds
    if option_type == 'call':
        K_min, K_max = S * 0.8, S * 1.5
    else:
        K_min, K_max = S * 0.5, S * 1.2

    # Binary search
    for _ in range(50):  # Max iterations
        K_mid = (K_min + K_max) / 2
        delta = option_delta(S, K_mid, T, r, sigma, option_type)

        if option_type == 'call':
            if abs(delta - target_delta) < 0.001:
                return K_mid
            if delta > target_delta:
                K_min = K_mid
            else:
                K_max = K_mid
        else:
            if abs(delta - target_delta) < 0.001:
                return K_mid
            if delta < target_delta:
                K_max = K_mid
            else:
                K_min = K_mid

    return K_mid


def round_to_strike(price, tick_size=1.0):
    """
    Round price to nearest valid option strike

    Standard option strike intervals:
    - $0.50 for stocks < $5
    - $1.00 for stocks $5-$25
    - $1.00 or $2.50 for stocks $25-$200
    - $5.00 for stocks >$200

    Args:
        price: Raw price
        tick_size: Minimum strike interval (default $1)

    Returns:
        Rounded strike price
    """
    if price < 5:
        tick = 0.50
    elif price < 25:
        tick = 1.00
    elif price < 200:
        tick = 1.00
    else:
        tick = max(tick_size, 1.0)

    return round(price / tick) * tick


# ============================================================================
# MARKET DATA FUNCTIONS
# ============================================================================

def estimate_iv_rank(ticker):
    """
    Estimate IV rank using historical volatility percentile

    IV Rank = percentile of current volatility vs 1-year historical range

    Args:
        ticker: Stock ticker symbol

    Returns:
        (current_iv, iv_rank) tuple
        current_iv: Estimated implied volatility (decimal)
        iv_rank: IV rank 0-100 (percentile)
    """
    if not YFINANCE_AVAILABLE:
        return 0.30, 50  # Default values

    try:
        stock = yf.Ticker(ticker)
        hist = stock.history(period="1y")

        # Calculate 20-day realized volatility
        returns = hist['Close'].pct_change().dropna()
        current_vol = returns.tail(20).std() * np.sqrt(252)

        # Calculate rolling volatility over past year
        rolling_vol = returns.rolling(20).std() * np.sqrt(252)
        rolling_vol = rolling_vol.dropna()

        # IV rank = percentile of current vol vs historical
        iv_rank = (rolling_vol < current_vol).sum() / len(rolling_vol) * 100

        return current_vol, iv_rank
    except:
        return 0.30, 50  # Default fallback


def get_current_price(ticker):
    """
    Fetch current stock price from Yahoo Finance

    Args:
        ticker: Stock ticker symbol

    Returns:
        Current price or None if unavailable
    """
    if not YFINANCE_AVAILABLE:
        return None

    try:
        stock = yf.Ticker(ticker)
        return stock.info.get('currentPrice') or stock.info.get('regularMarketPrice')
    except:
        return None


# ============================================================================
# IRON CONDOR CALCULATION METHODS
# ============================================================================

def calculate_iron_condor_delta_method(
    ticker: str,
    price: float,
    iv: float,
    dte: int,
    short_delta: float = 0.20,
    long_delta: float = 0.05,
    risk_free_rate: float = 0.05
) -> IronCondorStructure:
    """
    METHOD 1: Delta-Based Strike Selection

    Places strikes based on target delta levels:
    - Short strikes: 20 delta (80% probability OTM)
    - Long strikes: 5 delta (95% probability OTM)

    This is the most precise method as it directly uses option Greeks
    to target specific probability of profit levels.

    Args:
        ticker: Stock ticker
        price: Current stock price
        iv: Implied volatility (decimal, e.g., 0.32 = 32%)
        dte: Days to expiration
        short_delta: Target delta for short strikes (0.15-0.25 typical)
        long_delta: Target delta for long strikes (0.05-0.10 typical)
        risk_free_rate: Risk-free interest rate (decimal)

    Returns:
        IronCondorStructure with complete trade specification
    """
    T = dte / 365.0

    # Find strikes by target delta
    short_call_strike = find_strike_by_delta(price, T, risk_free_rate, iv, short_delta, 'call')
    long_call_strike = find_strike_by_delta(price, T, risk_free_rate, iv, long_delta, 'call')
    short_put_strike = find_strike_by_delta(price, T, risk_free_rate, iv, -short_delta, 'put')
    long_put_strike = find_strike_by_delta(price, T, risk_free_rate, iv, -long_delta, 'put')

    # Round to valid strikes
    short_call_strike = round_to_strike(short_call_strike)
    long_call_strike = round_to_strike(long_call_strike)
    short_put_strike = round_to_strike(short_put_strike)
    long_put_strike = round_to_strike(long_put_strike)

    # Calculate option prices using Black-Scholes
    short_call_price = black_scholes_call(price, short_call_strike, T, risk_free_rate, iv)
    long_call_price = black_scholes_call(price, long_call_strike, T, risk_free_rate, iv)
    short_put_price = black_scholes_put(price, short_put_strike, T, risk_free_rate, iv)
    long_put_price = black_scholes_put(price, long_put_strike, T, risk_free_rate, iv)

    # Calculate actual deltas
    actual_short_put_delta = option_delta(price, short_put_strike, T, risk_free_rate, iv, 'put')
    actual_short_call_delta = option_delta(price, short_call_strike, T, risk_free_rate, iv, 'call')

    # Calculate P&L metrics
    net_credit = (short_call_price - long_call_price + short_put_price - long_put_price) * 100
    max_profit = net_credit

    call_spread_width = long_call_strike - short_call_strike
    put_spread_width = short_put_strike - long_put_strike
    max_spread_width = max(call_spread_width, put_spread_width)

    max_loss = (max_spread_width * 100) - net_credit

    breakeven_lower = short_put_strike - (net_credit / 100)
    breakeven_upper = short_call_strike + (net_credit / 100)

    risk_reward_ratio = max_loss / max_profit if max_profit > 0 else 0
    profit_zone_width = short_call_strike - short_put_strike
    profit_zone_pct = (profit_zone_width / price) * 100

    # Probability of profit (simplified normal distribution approximation)
    pop = norm.cdf((short_call_strike - price) / (price * iv * np.sqrt(T))) - \
          norm.cdf((short_put_strike - price) / (price * iv * np.sqrt(T)))
    pop = pop * 100

    expiration = (datetime.now() + timedelta(days=dte)).strftime("%Y-%m-%d")

    return IronCondorStructure(
        ticker=ticker,
        current_price=price,
        expiration=expiration,
        dte=dte,
        long_put_strike=long_put_strike,
        short_put_strike=short_put_strike,
        short_call_strike=short_call_strike,
        long_call_strike=long_call_strike,
        long_put_price=long_put_price,
        short_put_price=short_put_price,
        short_call_price=short_call_price,
        long_call_price=long_call_price,
        short_put_delta=actual_short_put_delta,
        short_call_delta=actual_short_call_delta,
        net_credit=net_credit,
        max_profit=max_profit,
        max_loss=max_loss,
        breakeven_lower=breakeven_lower,
        breakeven_upper=breakeven_upper,
        risk_reward_ratio=risk_reward_ratio,
        profit_zone_width=profit_zone_width,
        profit_zone_pct=profit_zone_pct,
        pop=pop
    )


def calculate_iron_condor_std_dev_method(
    ticker: str,
    price: float,
    iv: float,
    dte: int,
    short_std_dev: float = 0.75,
    wing_width_std_dev: float = 0.75,
    risk_free_rate: float = 0.05
) -> IronCondorStructure:
    """
    METHOD 2: Standard Deviation Approach

    Places strikes based on expected price movement (standard deviations):
    - Short strikes: 0.75 SD from current price
    - Wings: Additional 0.75 SD width

    This method is theory-based and automatically scales with volatility.
    Higher IV = wider condor, Lower IV = tighter condor.

    Args:
        ticker: Stock ticker
        price: Current stock price
        iv: Implied volatility (decimal)
        dte: Days to expiration
        short_std_dev: Standard deviations for short strikes (0.5-1.0 typical)
        wing_width_std_dev: Additional std devs for wings (0.5-1.0 typical)
        risk_free_rate: Risk-free interest rate

    Returns:
        IronCondorStructure with complete trade specification
    """
    T = dte / 365.0

    # Calculate expected 1 standard deviation move
    std_dev_move = price * iv * np.sqrt(T)

    # Place short strikes at +/- short_std_dev
    short_call_strike = round_to_strike(price + (short_std_dev * std_dev_move))
    short_put_strike = round_to_strike(price - (short_std_dev * std_dev_move))

    # Place long strikes at additional wing_width_std_dev
    wing_width = wing_width_std_dev * std_dev_move
    long_call_strike = round_to_strike(short_call_strike + wing_width)
    long_put_strike = round_to_strike(short_put_strike - wing_width)

    # Calculate option prices
    short_call_price = black_scholes_call(price, short_call_strike, T, risk_free_rate, iv)
    long_call_price = black_scholes_call(price, long_call_strike, T, risk_free_rate, iv)
    short_put_price = black_scholes_put(price, short_put_strike, T, risk_free_rate, iv)
    long_put_price = black_scholes_put(price, long_put_strike, T, risk_free_rate, iv)

    # Calculate deltas
    short_put_delta = option_delta(price, short_put_strike, T, risk_free_rate, iv, 'put')
    short_call_delta = option_delta(price, short_call_strike, T, risk_free_rate, iv, 'call')

    # Calculate P&L
    net_credit = (short_call_price - long_call_price + short_put_price - long_put_price) * 100
    max_profit = net_credit

    call_spread_width = long_call_strike - short_call_strike
    put_spread_width = short_put_strike - long_put_strike
    max_spread_width = max(call_spread_width, put_spread_width)

    max_loss = (max_spread_width * 100) - net_credit

    breakeven_lower = short_put_strike - (net_credit / 100)
    breakeven_upper = short_call_strike + (net_credit / 100)

    risk_reward_ratio = max_loss / max_profit if max_profit > 0 else 0
    profit_zone_width = short_call_strike - short_put_strike
    profit_zone_pct = (profit_zone_width / price) * 100

    pop = norm.cdf((short_call_strike - price) / (price * iv * np.sqrt(T))) - \
          norm.cdf((short_put_strike - price) / (price * iv * np.sqrt(T)))
    pop = pop * 100

    expiration = (datetime.now() + timedelta(days=dte)).strftime("%Y-%m-%d")

    return IronCondorStructure(
        ticker=ticker,
        current_price=price,
        expiration=expiration,
        dte=dte,
        long_put_strike=long_put_strike,
        short_put_strike=short_put_strike,
        short_call_strike=short_call_strike,
        long_call_strike=long_call_strike,
        long_put_price=long_put_price,
        short_put_price=short_put_price,
        short_call_price=short_call_price,
        long_call_price=long_call_price,
        short_put_delta=short_put_delta,
        short_call_delta=short_call_delta,
        net_credit=net_credit,
        max_profit=max_profit,
        max_loss=max_loss,
        breakeven_lower=breakeven_lower,
        breakeven_upper=breakeven_upper,
        risk_reward_ratio=risk_reward_ratio,
        profit_zone_width=profit_zone_width,
        profit_zone_pct=profit_zone_pct,
        pop=pop
    )


def calculate_iron_condor_fixed_pct_method(
    ticker: str,
    price: float,
    iv: float,
    dte: int,
    short_otm_pct: float = 0.012,
    wing_width_dollars: float = 3.0,
    risk_free_rate: float = 0.05
) -> IronCondorStructure:
    """
    METHOD 3: Fixed Percentage Method

    Simplest approach using fixed percentages and dollar amounts:
    - Short strikes: 1.2% OTM
    - Wings: Fixed $3 width

    This method is easiest to execute and remember. Good for quick
    deployment without complex calculations.

    Args:
        ticker: Stock ticker
        price: Current stock price
        iv: Implied volatility (decimal)
        dte: Days to expiration
        short_otm_pct: Percentage OTM for shorts (0.01-0.02 typical)
        wing_width_dollars: Dollar width of protective wings
        risk_free_rate: Risk-free interest rate

    Returns:
        IronCondorStructure with complete trade specification
    """
    T = dte / 365.0

    # Place short strikes at fixed % OTM
    short_call_strike = round_to_strike(price * (1 + short_otm_pct))
    short_put_strike = round_to_strike(price * (1 - short_otm_pct))

    # Place long strikes at fixed dollar width
    long_call_strike = round_to_strike(short_call_strike + wing_width_dollars)
    long_put_strike = round_to_strike(short_put_strike - wing_width_dollars)

    # Calculate option prices
    short_call_price = black_scholes_call(price, short_call_strike, T, risk_free_rate, iv)
    long_call_price = black_scholes_call(price, long_call_strike, T, risk_free_rate, iv)
    short_put_price = black_scholes_put(price, short_put_strike, T, risk_free_rate, iv)
    long_put_price = black_scholes_put(price, long_put_strike, T, risk_free_rate, iv)

    # Calculate deltas
    short_put_delta = option_delta(price, short_put_strike, T, risk_free_rate, iv, 'put')
    short_call_delta = option_delta(price, short_call_strike, T, risk_free_rate, iv, 'call')

    # Calculate P&L
    net_credit = (short_call_price - long_call_price + short_put_price - long_put_price) * 100
    max_profit = net_credit

    call_spread_width = long_call_strike - short_call_strike
    put_spread_width = short_put_strike - long_put_strike
    max_spread_width = max(call_spread_width, put_spread_width)

    max_loss = (max_spread_width * 100) - net_credit

    breakeven_lower = short_put_strike - (net_credit / 100)
    breakeven_upper = short_call_strike + (net_credit / 100)

    risk_reward_ratio = max_loss / max_profit if max_profit > 0 else 0
    profit_zone_width = short_call_strike - short_put_strike
    profit_zone_pct = (profit_zone_width / price) * 100

    pop = norm.cdf((short_call_strike - price) / (price * iv * np.sqrt(T))) - \
          norm.cdf((short_put_strike - price) / (price * iv * np.sqrt(T)))
    pop = pop * 100

    expiration = (datetime.now() + timedelta(days=dte)).strftime("%Y-%m-%d")

    return IronCondorStructure(
        ticker=ticker,
        current_price=price,
        expiration=expiration,
        dte=dte,
        long_put_strike=long_put_strike,
        short_put_strike=short_put_strike,
        short_call_strike=short_call_strike,
        long_call_strike=long_call_strike,
        long_put_price=long_put_price,
        short_put_price=short_put_price,
        short_call_price=short_call_price,
        long_call_price=long_call_price,
        short_put_delta=short_put_delta,
        short_call_delta=short_call_delta,
        net_credit=net_credit,
        max_profit=max_profit,
        max_loss=max_loss,
        breakeven_lower=breakeven_lower,
        breakeven_upper=breakeven_upper,
        risk_reward_ratio=risk_reward_ratio,
        profit_zone_width=profit_zone_width,
        profit_zone_pct=profit_zone_pct,
        pop=pop
    )


# ============================================================================
# DISPLAY FUNCTIONS
# ============================================================================

def display_iron_condor(ic: IronCondorStructure, method_name: str):
    """
    Display iron condor structure in formatted output

    Args:
        ic: IronCondorStructure to display
        method_name: Name of calculation method
    """
    print(f"\n{'='*80}")
    print(f"IRON CONDOR - {method_name.upper()}")
    print(f"{'='*80}")
    print(f"\n{ic.ticker} @ ${ic.current_price:.2f}")
    print(f"Expiration: {ic.expiration} ({ic.dte} DTE)")
    print(f"\n{'-'*80}")
    print("STRUCTURE:")
    print(f"{'-'*80}")
    print(f"  Buy  ${ic.long_put_strike:>7.2f} Put   @ ${ic.long_put_price:>5.2f}  = -${ic.long_put_price * 100:>6.2f}")
    print(f"  Sell ${ic.short_put_strike:>7.2f} Put   @ ${ic.short_put_price:>5.2f}  = +${ic.short_put_price * 100:>6.2f}  (Δ={ic.short_put_delta:>6.3f})")
    print(f"  ----")
    print(f"  Sell ${ic.short_call_strike:>7.2f} Call  @ ${ic.short_call_price:>5.2f}  = +${ic.short_call_price * 100:>6.2f}  (Δ={ic.short_call_delta:>6.3f})")
    print(f"  Buy  ${ic.long_call_strike:>7.2f} Call  @ ${ic.long_call_price:>5.2f}  = -${ic.long_call_price * 100:>6.2f}")

    print(f"\n{'-'*80}")
    print("P&L ANALYSIS:")
    print(f"{'-'*80}")
    print(f"  Net Credit:        ${ic.net_credit:>8.2f}")
    print(f"  Max Profit:        ${ic.max_profit:>8.2f} (if expires between ${ic.short_put_strike:.2f} - ${ic.short_call_strike:.2f})")
    print(f"  Max Loss:          ${ic.max_loss:>8.2f} (if breaches wings)")
    print(f"  Risk/Reward:       {ic.risk_reward_ratio:>8.2f}:1")

    print(f"\n{'-'*80}")
    print("BREAKEVENS & RANGE:")
    print(f"{'-'*80}")
    print(f"  Lower Breakeven:   ${ic.breakeven_lower:>8.2f} ({((ic.breakeven_lower - ic.current_price) / ic.current_price * 100):>+6.2f}%)")
    print(f"  Upper Breakeven:   ${ic.breakeven_upper:>8.2f} ({((ic.breakeven_upper - ic.current_price) / ic.current_price * 100):>+6.2f}%)")
    print(f"  Profit Zone Width: ${ic.profit_zone_width:>8.2f} ({ic.profit_zone_pct:>6.2f}% of stock price)")
    print(f"  Probability of Profit: {ic.pop:>5.1f}%")

    print(f"\n{'-'*80}")
    print("DEPLOYMENT:")
    print(f"{'-'*80}")
    print(f"  Capital Required (cash-secured): ${(ic.short_put_strike + ic.short_call_strike) * 100:,.2f}")
    print(f"  Capital Required (margin):       ${ic.max_loss + ic.net_credit:,.2f}")
    print(f"  ROI on Max Risk:                 {(ic.max_profit / (ic.max_loss + ic.net_credit) * 100):>6.2f}%")

    put_spread_width = ic.short_put_strike - ic.long_put_strike
    call_spread_width = ic.long_call_strike - ic.short_call_strike

    print(f"\n{'-'*80}")
    print("WINGS:")
    print(f"{'-'*80}")
    print(f"  Put Spread Width:  ${put_spread_width:>6.2f} ({(put_spread_width / ic.current_price * 100):>5.2f}%)")
    print(f"  Call Spread Width: ${call_spread_width:>6.2f} ({(call_spread_width / ic.current_price * 100):>5.2f}%)")
    print(f"  Short Put Distance: {((ic.short_put_strike - ic.current_price) / ic.current_price * 100):>+6.2f}%")
    print(f"  Short Call Distance: {((ic.short_call_strike - ic.current_price) / ic.current_price * 100):>+6.2f}%")


# ============================================================================
# MAIN PROGRAM
# ============================================================================

def main():
    """Interactive iron condor calculator"""
    print("="*80)
    print("IRON CONDOR CALCULATOR - IV Crush Farming Strategy")
    print("Author: K. Iyer (Math & Markets)")
    print("="*80)

    # Get user inputs
    ticker = input("\nEnter ticker symbol (e.g., AAPL, SPY, NVDA): ").strip().upper()

    # Try to fetch current price
    current_price = get_current_price(ticker)
    if current_price:
        print(f"\nFetched current price: ${current_price:.2f}")
        use_fetched = input("Use this price? (y/n): ").strip().lower()
        if use_fetched != 'y':
            current_price = float(input("Enter current stock price: $"))
    else:
        current_price = float(input("Enter current stock price: $"))

    # Try to estimate IV
    iv_estimate, iv_rank = estimate_iv_rank(ticker)
    print(f"\nEstimated IV: {iv_estimate*100:.1f}% (IV Rank: {iv_rank:.0f}%)")
    use_estimated_iv = input("Use estimated IV? (y/n): ").strip().lower()

    if use_estimated_iv == 'y':
        iv = iv_estimate
    else:
        iv_input = float(input("Enter implied volatility (as %, e.g., 32 for 32%): "))
        iv = iv_input / 100

    dte = int(input("Enter days to expiration (DTE): "))

    print(f"\n{'-'*80}")
    print("CONFIGURATION:")
    print(f"{'-'*80}")
    print(f"  Ticker:     {ticker}")
    print(f"  Price:      ${current_price:.2f}")
    print(f"  IV:         {iv*100:.1f}%")
    print(f"  DTE:        {dte} days")
    print(f"{'-'*80}")

    # Calculate using all three methods
    print("\nCalculating iron condors using 3 methods...\n")

    # Method 1: Delta-based
    ic_delta = calculate_iron_condor_delta_method(
        ticker, current_price, iv, dte,
        short_delta=0.20,
        long_delta=0.05
    )
    display_iron_condor(ic_delta, "Delta-Based (20Δ/5Δ)")

    # Method 2: Standard deviation
    ic_std = calculate_iron_condor_std_dev_method(
        ticker, current_price, iv, dte,
        short_std_dev=0.75,
        wing_width_std_dev=0.75
    )
    display_iron_condor(ic_std, "Standard Deviation (0.75σ/0.75σ)")

    # Method 3: Fixed percentage (adjust wing width by stock price)
    if current_price < 50:
        wing_width = 1.0
    elif current_price < 150:
        wing_width = 2.0
    elif current_price < 300:
        wing_width = 3.0
    else:
        wing_width = 5.0

    ic_fixed = calculate_iron_condor_fixed_pct_method(
        ticker, current_price, iv, dte,
        short_otm_pct=0.012,
        wing_width_dollars=wing_width
    )
    display_iron_condor(ic_fixed, f"Fixed % (1.2% OTM, ${wing_width} wings)")

    # Comparison summary
    print("\n" + "="*80)
    print("METHOD COMPARISON")
    print("="*80)
    print(f"\n{'Method':<30} {'Credit':<12} {'Max Loss':<12} {'R/R':<10} {'POP':<8} {'Range %':<10}")
    print("-"*80)

    methods = [
        ("Delta-Based (20Δ/5Δ)", ic_delta),
        ("Std Dev (0.75σ/0.75σ)", ic_std),
        (f"Fixed % (1.2%, ${wing_width})", ic_fixed)
    ]

    for name, ic in methods:
        print(f"{name:<30} ${ic.net_credit:<11.2f} ${ic.max_loss:<11.2f} {ic.risk_reward_ratio:<10.2f} {ic.pop:<7.1f}% {ic.profit_zone_pct:<10.2f}%")

    # Recommendation
    print("\n" + "="*80)
    print("RECOMMENDATION FOR IV CRUSH FARMING:")
    print("="*80)

    # Pick method with best expected value (credit × probability)
    best_method = max(methods, key=lambda x: x[1].net_credit * (x[1].pop / 100))

    print(f"\nBest Method: {best_method[0]}")
    print(f"Reasoning: Highest expected value (Credit × POP)")
    print(f"Expected Value: ${best_method[1].net_credit * (best_method[1].pop / 100):.2f}")

    # Deployment checklist
    print("\n" + "="*80)
    print("DEPLOYMENT CHECKLIST:")
    print("="*80)
    print("[ ] IV Rank >60% ✓" if iv_rank > 60 else f"[ ] IV Rank >60% ✗ (current: {iv_rank:.0f}%)")
    print("[ ] No earnings in next 7-10 days")
    print("[ ] Spreads <$0.05 per leg")
    print("[ ] Open Interest >100 per strike")
    print("[ ] Risk/Reward <2:1 ✓" if best_method[1].risk_reward_ratio < 2 else f"[ ] Risk/Reward <2:1 ✗ (current: {best_method[1].risk_reward_ratio:.2f}:1)")
    print("[ ] POP >65% ✓" if best_method[1].pop > 65 else f"[ ] POP >65% ✗ (current: {best_method[1].pop:.1f}%)")

    print("\n" + "="*80)
    print("NOTES:")
    print("="*80)
    print("• This calculator uses Black-Scholes pricing (European options)")
    print("• Actual market prices may differ due to American exercise, dividends, etc.")
    print("• Always verify strikes, prices, and Greeks with your broker before trading")
    print("• IV Crush Farming works best when IV Rank >60% and no near-term events")
    print("• Target 2-7 DTE for maximum theta decay")
    print("• Deploy weekly for 52 opportunities/year vs 12 with monthlies")
    print("\n" + "="*80)


if __name__ == "__main__":
    main()
