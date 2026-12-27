
import requests
import pandas as pd
import numpy as np

from concurrent.futures import ThreadPoolExecutor, as_completed


# ============================================================
# MARKET CONFIGURATION
# ============================================================

MARKETS = {
    "BTC/USDT": {
        "OKX": "BTC-USDT",
        "KRAKEN": "XBTUSDT",
        "BINANCE": "BTCUSDT"
    },
    "ETH/USDT": {
        "OKX": "ETH-USDT",
        "KRAKEN": "ETHUSDT",
        "BINANCE": "ETHUSDT"
    },
    "BNB/USDT": {
        "OKX": "BNB-USDT",
        "KRAKEN": "BNBUSDT",
        "BINANCE": "BNBUSDT"
    },
    "SOL/USDT": {
        "OKX": "SOL-USDT",
        "KRAKEN": "SOLUSDT",
        "BINANCE": "SOLUSDT"
    },
    "XRP/USDT": {
        "OKX": "XRP-USDT",
        "KRAKEN": "XRPUSDT",
        "BINANCE": "XRPUSDT"
    },
    "BTC/USD": {
        "COINBASE": "BTC-USD"
    },
    "ETH/USD": {
        "COINBASE": "ETH-USD"
    },
    "SOL/USD": {
        "COINBASE": "SOL-USD"
    }
}


DISPLAY_LABELS = {
    "OKX": "Market A",
    "KRAKEN": "Market B",
    "COINBASE": "USD Market",
    "BINANCE": "Market C"
}


# ============================================================
# FETCH ORDER BOOK
# ============================================================

def fetch_order_book(provider, symbol):

    headers = {
        "User-Agent": "DeepBrainOrderBookAnalyzer/1.0"
    }

    timeout = 15

    if provider == "OKX":

        response = requests.get(
            "https://www.okx.com/api/v5/market/books",
            params={"instId": symbol, "sz": "100"},
            headers=headers,
            timeout=timeout
        )

        response.raise_for_status()
        payload = response.json()

        if payload.get("code") != "0":
            raise ValueError(payload.get("msg"))

        data = payload["data"][0]

        return {
            "bids": data["bids"],
            "asks": data["asks"]
        }

    elif provider == "KRAKEN":

        response = requests.get(
            "https://api.kraken.com/0/public/Depth",
            params={"pair": symbol, "count": "100"},
            headers=headers,
            timeout=timeout
        )

        response.raise_for_status()
        payload = response.json()

        if payload.get("error"):
            raise ValueError(str(payload["error"]))

        book = next(iter(payload["result"].values()))

        return {
            "bids": book["bids"],
            "asks": book["asks"]
        }

    elif provider == "COINBASE":

        response = requests.get(
            f"https://api.exchange.coinbase.com/products/{symbol}/book",
            params={"level": "2"},
            headers=headers,
            timeout=timeout
        )

        response.raise_for_status()
        payload = response.json()

        return {
            "bids": payload["bids"],
            "asks": payload["asks"]
        }

    elif provider == "BINANCE":

        response = requests.get(
            "https://api.binance.com/api/v3/depth",
            params={"symbol": symbol, "limit": 100},
            headers=headers,
            timeout=timeout
        )

        response.raise_for_status()
        payload = response.json()

        return {
            "bids": payload["bids"],
            "asks": payload["asks"]
        }

    else:
        raise ValueError("Unknown provider")


# ============================================================
# NORMALIZE ORDER BOOK
# ============================================================

def normalize_side(levels, ascending):

    cleaned = []

    for level in levels:

        if len(level) < 2:
            continue

        try:

            price = float(level[0])
            quantity = float(level[1])

            if (
                not np.isfinite(price)
                or not np.isfinite(quantity)
                or price <= 0
                or quantity <= 0
            ):
                continue

            cleaned.append({
                "Price": price,
                "Quantity": quantity,
                "Liquidity": price * quantity
            })

        except (ValueError, TypeError):
            continue

    df = pd.DataFrame(
        cleaned,
        columns=["Price", "Quantity", "Liquidity"]
    )

    return df.sort_values(
        "Price",
        ascending=ascending
    ).reset_index(drop=True)


def normalize_order_book(raw_book):

    bids = normalize_side(
        raw_book["bids"],
        ascending=False
    )

    asks = normalize_side(
        raw_book["asks"],
        ascending=True
    )

    return {
        "bids": bids,
        "asks": asks
    }


# ============================================================
# ORDER BOOK ANALYSIS
# ============================================================

def analyze_order_book(book):

    bids = book["bids"]
    asks = book["asks"]

    if bids.empty or asks.empty:
        raise ValueError("Insufficient order-book data")

    best_bid = bids["Price"].iloc[0]
    best_ask = asks["Price"].iloc[0]

    mid_price = (best_bid + best_ask) / 2

    spread = best_ask - best_bid

    spread_percentage = (
        spread / mid_price
    ) * 100 if mid_price else 0

    bid_liquidity = bids["Liquidity"].sum()
    ask_liquidity = asks["Liquidity"].sum()

    total_liquidity = bid_liquidity + ask_liquidity

    imbalance = (
        (bid_liquidity - ask_liquidity)
        / total_liquidity
    ) * 100 if total_liquidity else 0

    return {
        "Best Bid": best_bid,
        "Best Ask": best_ask,
        "Mid Price": mid_price,
        "Spread": spread,
        "Spread %": spread_percentage,
        "Bid Liquidity": bid_liquidity,
        "Ask Liquidity": ask_liquidity,
        "Total Liquidity": total_liquidity,
        "Imbalance %": imbalance,
        "Bid Levels": len(bids),
        "Ask Levels": len(asks)
    }


# ============================================================
# ORDER WALL DETECTION
# ============================================================

def detect_order_walls(
    book,
    max_walls=10,
    percentile=95,
    min_size_multiplier=2.0,
    market_label=None
):

    bids = book["bids"].copy()
    asks = book["asks"].copy()

    empty_columns = [
        "Price",
        "Quantity",
        "Liquidity",
        "Distance from Mid (%)",
        "Size Multiple",
        "Liquidity Multiple",
        "Wall Type"
    ]

    empty_walls = pd.DataFrame(
        columns=empty_columns
    )

    if bids.empty or asks.empty:

        raise ValueError(
            "Insufficient order-book data for wall detection"
        )

    if not 0 < percentile <= 100:
        raise ValueError("Percentile must be between 0 and 100")

    if max_walls < 1:
        raise ValueError("Maximum walls must be at least 1")

    best_bid = bids["Price"].max()
    best_ask = asks["Price"].min()

    mid_price = (best_bid + best_ask) / 2

    if not np.isfinite(mid_price) or mid_price <= 0:
        raise ValueError("Invalid mid-price")

    # --------------------------------------------------------
    # INTERNAL WALL DETECTION FUNCTION
    # --------------------------------------------------------

    def detect_side(side_data, wall_type):

        if side_data.empty:

            return empty_walls.copy(), {
                "quantity_threshold": 0,
                "liquidity_threshold": 0,
                "average_quantity": 0,
                "average_liquidity": 0
            }

        quantities = side_data["Quantity"].to_numpy(
            dtype=float
        )

        liquidity_values = side_data["Liquidity"].to_numpy(
            dtype=float
        )

        average_quantity = float(np.mean(quantities))

        average_liquidity = float(
            np.mean(liquidity_values)
        )

        quantity_threshold = float(
            np.percentile(quantities, percentile)
        )

        liquidity_threshold = float(
            np.percentile(liquidity_values, percentile)
        )

        # Avoid division by zero.

        if average_quantity <= 0 or average_liquidity <= 0:

            return empty_walls.copy(), {
                "quantity_threshold": quantity_threshold,
                "liquidity_threshold": liquidity_threshold,
                "average_quantity": average_quantity,
                "average_liquidity": average_liquidity
            }

        walls = side_data[
            (
                side_data["Quantity"]
                >= quantity_threshold
            )
            &
            (
                side_data["Quantity"]
                >= average_quantity * min_size_multiplier
            )
            &
            (
                side_data["Liquidity"]
                >= liquidity_threshold
            )
        ].copy()

        if walls.empty:

            return empty_walls.copy(), {
                "quantity_threshold": quantity_threshold,
                "liquidity_threshold": liquidity_threshold,
                "average_quantity": average_quantity,
                "average_liquidity": average_liquidity
            }

        # ----------------------------------------------------
        # DISTANCE FROM MID-PRICE
        # ----------------------------------------------------

        if wall_type == "BUY WALL":

            walls["Distance from Mid (%)"] = (
                (mid_price - walls["Price"])
                / mid_price
            ) * 100

        else:

            walls["Distance from Mid (%)"] = (
                (walls["Price"] - mid_price)
                / mid_price
            ) * 100

        # ----------------------------------------------------
        # WALL STRENGTH
        # ----------------------------------------------------

        walls["Size Multiple"] = (
            walls["Quantity"] / average_quantity
        )

        walls["Liquidity Multiple"] = (
            walls["Liquidity"] / average_liquidity
        )

        walls["Wall Type"] = wall_type

        walls = walls.sort_values(
            "Liquidity",
            ascending=False
        )

        walls = walls[empty_columns].head(
            max_walls
        ).reset_index(drop=True)

        return walls, {
            "quantity_threshold": quantity_threshold,
            "liquidity_threshold": liquidity_threshold,
            "average_quantity": average_quantity,
            "average_liquidity": average_liquidity
        }

    # --------------------------------------------------------
    # DETECT BUY AND SELL WALLS
    # --------------------------------------------------------

    bid_walls, bid_stats = detect_side(
        bids,
        "BUY WALL"
    )

    ask_walls, ask_stats = detect_side(
        asks,
        "SELL WALL"
    )

    # --------------------------------------------------------
    # RETURN RESULTS
    # --------------------------------------------------------

    return {
        "market": market_label,
        "mid_price": mid_price,

        "bid_walls": bid_walls,
        "ask_walls": ask_walls,

        "bid_wall_count": len(bid_walls),
        "ask_wall_count": len(ask_walls),

        "total_bid_wall_liquidity": float(
            bid_walls["Liquidity"].sum()
        ),

        "total_ask_wall_liquidity": float(
            ask_walls["Liquidity"].sum()
        ),

        "bid_quantity_threshold": bid_stats[
            "quantity_threshold"
        ],

        "ask_quantity_threshold": ask_stats[
            "quantity_threshold"
        ],

        "bid_liquidity_threshold": bid_stats[
            "liquidity_threshold"
        ],

        "ask_liquidity_threshold": ask_stats[
            "liquidity_threshold"
        ],

        "average_bid_quantity": bid_stats[
            "average_quantity"
        ],

        "average_ask_quantity": ask_stats[
            "average_quantity"
        ],

        "average_bid_liquidity": bid_stats[
            "average_liquidity"
        ],

        "average_ask_liquidity": ask_stats[
            "average_liquidity"
        ]
    }


# ============================================================
# ANALYZE WALLS ACROSS AVAILABLE MARKETS
# ============================================================

def analyze_order_walls(
    normalized_books,
    max_walls=10,
    percentile=95,
    min_size_multiplier=2.0
):

    results = {}

    for market_label, book in normalized_books.items():

        try:

            results[market_label] = detect_order_walls(
                book=book,
                max_walls=max_walls,
                percentile=percentile,
                min_size_multiplier=min_size_multiplier,
                market_label=market_label
            )

        except Exception as error:

            results[market_label] = {
                "market": market_label,
                "error": str(error)
            }

    return results


# ============================================================
# RETRIEVE MARKET DATA
# ============================================================

def retrieve_market_data(trading_pair):

    if trading_pair not in MARKETS:
        raise ValueError("Unsupported trading pair")

    pair_config = MARKETS[trading_pair]

    raw_books = {}
    normalized_books = {}
    analyses = {}
    statuses = {}

    with ThreadPoolExecutor(max_workers=4) as executor:

        futures = {
            executor.submit(
                fetch_order_book,
                provider,
                symbol
            ): provider

            for provider, symbol in pair_config.items()
        }

        for future in as_completed(futures):

            provider = futures[future]

            try:

                raw_book = future.result()

                book = normalize_order_book(raw_book)

                analysis = analyze_order_book(book)

                market_name = (
                    f"{trading_pair} "
                    f"{DISPLAY_LABELS[provider]}"
                )

                raw_books[market_name] = raw_book
                normalized_books[market_name] = book
                analyses[market_name] = analysis

                statuses[market_name] = "SUCCESS"

            except Exception as error:

                statuses[provider] = (
                    f"UNAVAILABLE: {error}"
                )

    return {
        "trading_pair": trading_pair,
        "raw_books": raw_books,
        "normalized_books": normalized_books,
        "analyses": analyses,
        "statuses": statuses
    }

# ============================================================
# STAGE 10.7: MARKET INTELLIGENCE DECISION ENGINE
# ============================================================

import numpy as np
import pandas as pd


def build_market_intelligence(market_data, wall_analysis):

    analyses = market_data["analyses"]
    books = market_data["normalized_books"]

    decision_results = {}

    for market, data in analyses.items():

        overall_imbalance = data["Imbalance %"]
        spread_percentage = data["Spread %"]

        # ----------------------------------------------------
        # 1. OVERALL LIQUIDITY SIGNAL
        # ----------------------------------------------------

        if overall_imbalance > 5:
            overall_signal = "BUY-SIDE DOMINANCE"

        elif overall_imbalance < -5:
            overall_signal = "SELL-SIDE DOMINANCE"

        else:
            overall_signal = "BALANCED"

        # ----------------------------------------------------
        # 2. NEAR-PRICE LIQUIDITY
        # ----------------------------------------------------

        book = books[market]

        near_bids = book["bids"].head(10)
        near_asks = book["asks"].head(10)

        near_bid_liquidity = near_bids["Liquidity"].sum()
        near_ask_liquidity = near_asks["Liquidity"].sum()

        near_total = near_bid_liquidity + near_ask_liquidity

        if near_total > 0:

            near_imbalance = (
                (near_bid_liquidity - near_ask_liquidity)
                / near_total
            ) * 100

        else:
            near_imbalance = 0

        if near_imbalance > 5:
            near_signal = "BUY-SIDE DOMINANCE"

        elif near_imbalance < -5:
            near_signal = "SELL-SIDE DOMINANCE"

        else:
            near_signal = "BALANCED"

        # ----------------------------------------------------
        # 3. LIQUIDITY STRUCTURE
        # ----------------------------------------------------

        if overall_signal == near_signal:
            liquidity_structure = "CONSISTENT"

        else:
            liquidity_structure = "CONFLICTING"

        # ----------------------------------------------------
        # 4. SPREAD CONDITION
        # ----------------------------------------------------

        if spread_percentage <= 0.005:
            spread_condition = "TIGHT"

        elif spread_percentage <= 0.05:
            spread_condition = "MODERATE"

        else:
            spread_condition = "WIDE"

        # ----------------------------------------------------
        # 5. CLOSEST ORDER WALLS
        # ----------------------------------------------------

        wall_data = wall_analysis.get(market, {})

        buy_walls = wall_data.get(
            "bid_walls",
            pd.DataFrame()
        )

        sell_walls = wall_data.get(
            "ask_walls",
            pd.DataFrame()
        )

        closest_buy = None
        closest_sell = None

        if not buy_walls.empty:

            closest_buy = buy_walls.sort_values(
                "Distance from Mid (%)"
            ).iloc[0]

        if not sell_walls.empty:

            closest_sell = sell_walls.sort_values(
                "Distance from Mid (%)"
            ).iloc[0]

        buy_distance = (
            closest_buy["Distance from Mid (%)"]
            if closest_buy is not None else np.nan
        )

        sell_distance = (
            closest_sell["Distance from Mid (%)"]
            if closest_sell is not None else np.nan
        )

        # ----------------------------------------------------
        # 6. MARKET DECISION RESULTS
        # ----------------------------------------------------

        decision_results[market] = {

            "Overall Signal": overall_signal,

            "Near-Price Signal": near_signal,

            "Liquidity Structure": liquidity_structure,

            "Spread Condition": spread_condition,

            "Overall Imbalance %": overall_imbalance,

            "Near Imbalance %": near_imbalance,

            "Buy Wall Count": len(buy_walls),

            "Sell Wall Count": len(sell_walls),

            "Buy Wall Distance %": buy_distance,

            "Sell Wall Distance %": sell_distance

        }

    return decision_results


# ============================================================
# CROSS-MARKET LIQUIDITY AGREEMENT
# ============================================================

def calculate_market_agreement(decision_results, signal_type):

    signals = [
        result[signal_type]
        for result in decision_results.values()
    ]

    buy_count = signals.count("BUY-SIDE DOMINANCE")
    sell_count = signals.count("SELL-SIDE DOMINANCE")
    balanced_count = signals.count("BALANCED")

    total = len(signals)

    if total == 0:

        conclusion = "NO MARKET DATA"

    elif buy_count == total:

        conclusion = "UNANIMOUS BUY-SIDE DOMINANCE"

    elif sell_count == total:

        conclusion = "UNANIMOUS SELL-SIDE DOMINANCE"

    elif buy_count > 0 and sell_count > 0:

        conclusion = "CONFLICTING CONDITIONS"

    elif balanced_count == total:

        conclusion = "UNANIMOUSLY BALANCED"

    else:

        conclusion = "MIXED / PARTIAL AGREEMENT"

    return {

        "Buy Dominance": buy_count,

        "Sell Dominance": sell_count,

        "Balanced": balanced_count,

        "Markets Analyzed": total,

        "Conclusion": conclusion

    }


print("Stage 10.7 Market Intelligence functions added.")

# ============================================================
# STAGE 10.6 — HISTORICAL DATA TRACKING
# ============================================================

import os
from datetime import datetime, timezone


def record_historical_snapshot(
    trading_pair,
    analyses,
    wall_results,
    snapshot_time,
    market_history_file="deep_brain_market_history.csv",
    wall_history_file="deep_brain_wall_history.csv"
):

    market_rows = []
    wall_rows = []

    snapshot_id = f"{trading_pair}_{snapshot_time}"

    # --------------------------------------------------------
    # 1. RECORD MARKET METRICS
    # --------------------------------------------------------

    for market, analysis in analyses.items():

        market_rows.append({

            "Snapshot ID": snapshot_id,

            "Timestamp": snapshot_time,

            "Trading Pair": trading_pair,

            "Market": market,

            "Mid Price": analysis["Mid Price"],

            "Bid Liquidity": analysis["Bid Liquidity"],

            "Ask Liquidity": analysis["Ask Liquidity"],

            "Total Liquidity": analysis["Total Liquidity"],

            "Spread": analysis["Spread"],

            "Spread %": analysis["Spread %"],

            "Imbalance %": analysis["Imbalance %"],

            "Bid Levels": analysis["Bid Levels"],

            "Ask Levels": analysis["Ask Levels"]

        })

    # --------------------------------------------------------
    # 2. RECORD DETECTED ORDER WALLS
    # --------------------------------------------------------

    for market, data in wall_results.items():

        for wall_type, key in [
            ("BUY", "bid_walls"),
            ("SELL", "ask_walls")
        ]:

            walls = data.get(key, pd.DataFrame())

            if walls.empty:
                continue

            for _, wall in walls.iterrows():

                wall_rows.append({

                    "Snapshot ID": snapshot_id,

                    "Timestamp": snapshot_time,

                    "Trading Pair": trading_pair,

                    "Market": market,

                    "Wall Type": wall_type,

                    "Price": wall["Price"],

                    "Quantity": wall["Quantity"],

                    "Liquidity": wall["Liquidity"],

                    "Distance from Mid (%)": (
                        wall["Distance from Mid (%)"]
                    )

                })

    # --------------------------------------------------------
    # 3. SAVE MARKET HISTORY WITHOUT DUPLICATING SNAPSHOTS
    # --------------------------------------------------------

    market_df = pd.DataFrame(market_rows)

    if not market_df.empty:

        if os.path.exists(market_history_file):

            existing = pd.read_csv(market_history_file)

            existing_keys = set(
                zip(
                    existing["Snapshot ID"],
                    existing["Market"]
                )
            )

            market_df = market_df[
                ~market_df.apply(
                    lambda row: (
                        row["Snapshot ID"],
                        row["Market"]
                    ) in existing_keys,
                    axis=1
                )
            ]

        if not market_df.empty:

            market_df.to_csv(
                market_history_file,
                mode="a",
                header=not os.path.exists(market_history_file),
                index=False
            )

    # --------------------------------------------------------
    # 4. SAVE WALL HISTORY WITHOUT DUPLICATION
    # --------------------------------------------------------

    wall_df = pd.DataFrame(wall_rows)

    if not wall_df.empty:

        if os.path.exists(wall_history_file):

            existing = pd.read_csv(wall_history_file)

            existing_keys = set(
                zip(
                    existing["Snapshot ID"],
                    existing["Market"],
                    existing["Wall Type"],
                    existing["Price"]
                )
            )

            wall_df = wall_df[
                ~wall_df.apply(
                    lambda row: (
                        row["Snapshot ID"],
                        row["Market"],
                        row["Wall Type"],
                        row["Price"]
                    ) in existing_keys,
                    axis=1
                )
            ]

        if not wall_df.empty:

            wall_df.to_csv(
                wall_history_file,
                mode="a",
                header=not os.path.exists(wall_history_file),
                index=False
            )

    return {

        "Market Records Added": len(market_df),

        "Wall Records Added": len(wall_df),

        "Market History File": market_history_file,

        "Wall History File": wall_history_file

    }


# ============================================================
# STAGE 10.6 — LOAD HISTORICAL DATA
# ============================================================

def load_historical_data(
    market_history_file="deep_brain_market_history.csv",
    wall_history_file="deep_brain_wall_history.csv"
):

    if os.path.exists(market_history_file):

        market_history = pd.read_csv(
            market_history_file
        )

    else:

        market_history = pd.DataFrame()

    if os.path.exists(wall_history_file):

        wall_history = pd.read_csv(
            wall_history_file
        )

    else:

        wall_history = pd.DataFrame()

    return {

        "market_history": market_history,

        "wall_history": wall_history

    }

# ============================================================
# STAGE 10.6 — HISTORICAL DATA TRACKING
# ============================================================

import os
from datetime import datetime, timezone


def record_historical_snapshot(
    trading_pair,
    analyses,
    wall_results,
    snapshot_time,
    market_history_file="deep_brain_market_history.csv",
    wall_history_file="deep_brain_wall_history.csv"
):

    market_rows = []
    wall_rows = []

    snapshot_id = f"{trading_pair}_{snapshot_time}"

    # --------------------------------------------------------
    # 1. RECORD MARKET METRICS
    # --------------------------------------------------------

    for market, analysis in analyses.items():

        market_rows.append({

            "Snapshot ID": snapshot_id,

            "Timestamp": snapshot_time,

            "Trading Pair": trading_pair,

            "Market": market,

            "Mid Price": analysis["Mid Price"],

            "Bid Liquidity": analysis["Bid Liquidity"],

            "Ask Liquidity": analysis["Ask Liquidity"],

            "Total Liquidity": analysis["Total Liquidity"],

            "Spread": analysis["Spread"],

            "Spread %": analysis["Spread %"],

            "Imbalance %": analysis["Imbalance %"],

            "Bid Levels": analysis["Bid Levels"],

            "Ask Levels": analysis["Ask Levels"]

        })

    # --------------------------------------------------------
    # 2. RECORD DETECTED ORDER WALLS
    # --------------------------------------------------------

    for market, data in wall_results.items():

        for wall_type, key in [
            ("BUY", "bid_walls"),
            ("SELL", "ask_walls")
        ]:

            walls = data.get(key, pd.DataFrame())

            if walls.empty:
                continue

            for _, wall in walls.iterrows():

                wall_rows.append({

                    "Snapshot ID": snapshot_id,

                    "Timestamp": snapshot_time,

                    "Trading Pair": trading_pair,

                    "Market": market,

                    "Wall Type": wall_type,

                    "Price": wall["Price"],

                    "Quantity": wall["Quantity"],

                    "Liquidity": wall["Liquidity"],

                    "Distance from Mid (%)": (
                        wall["Distance from Mid (%)"]
                    )

                })

    # --------------------------------------------------------
    # 3. SAVE MARKET HISTORY WITHOUT DUPLICATING SNAPSHOTS
    # --------------------------------------------------------

    market_df = pd.DataFrame(market_rows)

    if not market_df.empty:

        if os.path.exists(market_history_file):

            existing = pd.read_csv(market_history_file)

            existing_keys = set(
                zip(
                    existing["Snapshot ID"],
                    existing["Market"]
                )
            )

            market_df = market_df[
                ~market_df.apply(
                    lambda row: (
                        row["Snapshot ID"],
                        row["Market"]
                    ) in existing_keys,
                    axis=1
                )
            ]

        if not market_df.empty:

            market_df.to_csv(
                market_history_file,
                mode="a",
                header=not os.path.exists(market_history_file),
                index=False
            )

    # --------------------------------------------------------
    # 4. SAVE WALL HISTORY WITHOUT DUPLICATION
    # --------------------------------------------------------

    wall_df = pd.DataFrame(wall_rows)

    if not wall_df.empty:

        if os.path.exists(wall_history_file):

            existing = pd.read_csv(wall_history_file)

            existing_keys = set(
                zip(
                    existing["Snapshot ID"],
                    existing["Market"],
                    existing["Wall Type"],
                    existing["Price"]
                )
            )

            wall_df = wall_df[
                ~wall_df.apply(
                    lambda row: (
                        row["Snapshot ID"],
                        row["Market"],
                        row["Wall Type"],
                        row["Price"]
                    ) in existing_keys,
                    axis=1
                )
            ]

        if not wall_df.empty:

            wall_df.to_csv(
                wall_history_file,
                mode="a",
                header=not os.path.exists(wall_history_file),
                index=False
            )

    return {

        "Market Records Added": len(market_df),

        "Wall Records Added": len(wall_df),

        "Market History File": market_history_file,

        "Wall History File": wall_history_file

    }


# ============================================================
# STAGE 10.6 — LOAD HISTORICAL DATA
# ============================================================

def load_historical_data(
    market_history_file="deep_brain_market_history.csv",
    wall_history_file="deep_brain_wall_history.csv"
):

    if os.path.exists(market_history_file):

        market_history = pd.read_csv(
            market_history_file
        )

    else:

        market_history = pd.DataFrame()

    if os.path.exists(wall_history_file):

        wall_history = pd.read_csv(
            wall_history_file
        )

    else:

        wall_history = pd.DataFrame()

    return {

        "market_history": market_history,

        "wall_history": wall_history

    }

# ============================================================
# STAGE 10.6 — HISTORICAL DATA TRACKING
# ============================================================

import os
from datetime import datetime, timezone


def record_historical_snapshot(
    trading_pair,
    analyses,
    wall_results,
    snapshot_time,
    market_history_file="deep_brain_market_history.csv",
    wall_history_file="deep_brain_wall_history.csv"
):

    market_rows = []
    wall_rows = []

    snapshot_id = f"{trading_pair}_{snapshot_time}"

    # --------------------------------------------------------
    # 1. RECORD MARKET METRICS
    # --------------------------------------------------------

    for market, analysis in analyses.items():

        market_rows.append({

            "Snapshot ID": snapshot_id,

            "Timestamp": snapshot_time,

            "Trading Pair": trading_pair,

            "Market": market,

            "Mid Price": analysis["Mid Price"],

            "Bid Liquidity": analysis["Bid Liquidity"],

            "Ask Liquidity": analysis["Ask Liquidity"],

            "Total Liquidity": analysis["Total Liquidity"],

            "Spread": analysis["Spread"],

            "Spread %": analysis["Spread %"],

            "Imbalance %": analysis["Imbalance %"],

            "Bid Levels": analysis["Bid Levels"],

            "Ask Levels": analysis["Ask Levels"]

        })

    # --------------------------------------------------------
    # 2. RECORD DETECTED ORDER WALLS
    # --------------------------------------------------------

    for market, data in wall_results.items():

        for wall_type, key in [
            ("BUY", "bid_walls"),
            ("SELL", "ask_walls")
        ]:

            walls = data.get(key, pd.DataFrame())

            if walls.empty:
                continue

            for _, wall in walls.iterrows():

                wall_rows.append({

                    "Snapshot ID": snapshot_id,

                    "Timestamp": snapshot_time,

                    "Trading Pair": trading_pair,

                    "Market": market,

                    "Wall Type": wall_type,

                    "Price": wall["Price"],

                    "Quantity": wall["Quantity"],

                    "Liquidity": wall["Liquidity"],

                    "Distance from Mid (%)": (
                        wall["Distance from Mid (%)"]
                    )

                })

    # --------------------------------------------------------
    # 3. SAVE MARKET HISTORY WITHOUT DUPLICATING SNAPSHOTS
    # --------------------------------------------------------

    market_df = pd.DataFrame(market_rows)

    if not market_df.empty:

        if os.path.exists(market_history_file):

            existing = pd.read_csv(market_history_file)

            existing_keys = set(
                zip(
                    existing["Snapshot ID"],
                    existing["Market"]
                )
            )

            market_df = market_df[
                ~market_df.apply(
                    lambda row: (
                        row["Snapshot ID"],
                        row["Market"]
                    ) in existing_keys,
                    axis=1
                )
            ]

        if not market_df.empty:

            market_df.to_csv(
                market_history_file,
                mode="a",
                header=not os.path.exists(market_history_file),
                index=False
            )

    # --------------------------------------------------------
    # 4. SAVE WALL HISTORY WITHOUT DUPLICATION
    # --------------------------------------------------------

    wall_df = pd.DataFrame(wall_rows)

    if not wall_df.empty:

        if os.path.exists(wall_history_file):

            existing = pd.read_csv(wall_history_file)

            existing_keys = set(
                zip(
                    existing["Snapshot ID"],
                    existing["Market"],
                    existing["Wall Type"],
                    existing["Price"]
                )
            )

            wall_df = wall_df[
                ~wall_df.apply(
                    lambda row: (
                        row["Snapshot ID"],
                        row["Market"],
                        row["Wall Type"],
                        row["Price"]
                    ) in existing_keys,
                    axis=1
                )
            ]

        if not wall_df.empty:

            wall_df.to_csv(
                wall_history_file,
                mode="a",
                header=not os.path.exists(wall_history_file),
                index=False
            )

    return {

        "Market Records Added": len(market_df),

        "Wall Records Added": len(wall_df),

        "Market History File": market_history_file,

        "Wall History File": wall_history_file

    }


# ============================================================
# STAGE 10.6 — LOAD HISTORICAL DATA
# ============================================================

def load_historical_data(
    market_history_file="deep_brain_market_history.csv",
    wall_history_file="deep_brain_wall_history.csv"
):

    if os.path.exists(market_history_file):

        market_history = pd.read_csv(
            market_history_file
        )

    else:

        market_history = pd.DataFrame()

    if os.path.exists(wall_history_file):

        wall_history = pd.read_csv(
            wall_history_file
        )

    else:

        wall_history = pd.DataFrame()

    return {

        "market_history": market_history,

        "wall_history": wall_history

    }

# ============================================================
# STAGE 10.7 — HISTORICAL MARKET TREND ANALYSIS
# ============================================================

def analyze_market_history(
    market_history,
    trading_pair,
    market=None
):

    if market_history.empty:
        return pd.DataFrame()

    history = market_history[
        market_history["Trading Pair"] == trading_pair
    ].copy()

    if market is not None:
        history = history[
            history["Market"] == market
        ]

    if history.empty:
        return pd.DataFrame()

    history["Timestamp"] = pd.to_datetime(
        history["Timestamp"],
        utc=True
    )

    history = history.sort_values("Timestamp")

    results = []

    for market_name, group in history.groupby("Market"):

        group = group.sort_values("Timestamp")

        first = group.iloc[0]
        latest = group.iloc[-1]

        def percentage_change(old, new):

            if old == 0:
                return None

            return ((new - old) / abs(old)) * 100

        results.append({

            "Market": market_name,

            "Observations": len(group),

            "First Mid Price": first["Mid Price"],

            "Latest Mid Price": latest["Mid Price"],

            "Price Change %": percentage_change(
                first["Mid Price"],
                latest["Mid Price"]
            ),

            "Bid Liquidity Change %": percentage_change(
                first["Bid Liquidity"],
                latest["Bid Liquidity"]
            ),

            "Ask Liquidity Change %": percentage_change(
                first["Ask Liquidity"],
                latest["Ask Liquidity"]
            ),

            "Imbalance Change": (
                latest["Imbalance %"]
                - first["Imbalance %"]
            ),

            "Latest Imbalance %": latest["Imbalance %"],

            "Latest Spread": latest["Spread"]

        })

    return pd.DataFrame(results)


# ============================================================
# STAGE 10.7 — ORDER WALL PERSISTENCE ANALYSIS
# ============================================================

def analyze_wall_persistence(
    wall_history,
    trading_pair,
    tolerance_pct=0.05
):

    if wall_history.empty:
        return pd.DataFrame()

    history = wall_history[
        wall_history["Trading Pair"] == trading_pair
    ].copy()

    if history.empty:
        return pd.DataFrame()

    history["Timestamp"] = pd.to_datetime(
        history["Timestamp"],
        utc=True
    )

    results = []

    for (market, wall_type), group in history.groupby(
        ["Market", "Wall Type"]
    ):

        group = group.sort_values("Price").copy()

        clusters = []

        for _, row in group.iterrows():

            matched = False

            for cluster in clusters:

                reference_price = cluster["Reference Price"]

                difference_pct = (
                    abs(row["Price"] - reference_price)
                    / reference_price
                ) * 100

                if difference_pct <= tolerance_pct:

                    cluster["Rows"].append(row)

                    cluster["Reference Price"] = (
                        sum(
                            item["Price"]
                            for item in cluster["Rows"]
                        ) / len(cluster["Rows"])
                    )

                    matched = True
                    break

            if not matched:

                clusters.append({

                    "Reference Price": row["Price"],

                    "Rows": [row]

                })

        total_snapshots = group["Snapshot ID"].nunique()

        for cluster in clusters:

            rows = cluster["Rows"]

            snapshot_count = len(
                set(
                    row["Snapshot ID"]
                    for row in rows
                )
            )

            if snapshot_count < 2:
                continue

            average_price = sum(
                row["Price"] for row in rows
            ) / len(rows)

            results.append({

                "Market": market,

                "Wall Type": wall_type,

                "Average Price": average_price,

                "Observations": len(rows),

                "Snapshots Detected": snapshot_count,

                "Total Snapshots": total_snapshots,

                "Persistence %": (
                    snapshot_count / total_snapshots
                ) * 100,

                "Average Liquidity": sum(
                    row["Liquidity"] for row in rows
                ) / len(rows)

            })

    return pd.DataFrame(results)

# ============================================================
# STAGE 10.6 — HISTORICAL DATA TRACKING
# ============================================================

import os
from datetime import datetime, timezone


# ============================================================
# 1. RECORD HISTORICAL SNAPSHOT
# ============================================================

def record_historical_snapshot(
    trading_pair,
    analyses,
    wall_results,
    snapshot_time,
    market_history_file="deep_brain_market_history.csv",
    wall_history_file="deep_brain_wall_history.csv"
):

    market_rows = []
    wall_rows = []

    snapshot_id = f"{trading_pair}_{snapshot_time}"

    # --------------------------------------------------------
    # RECORD MARKET METRICS
    # --------------------------------------------------------

    for market, analysis in analyses.items():

        market_rows.append({

            "Snapshot ID": snapshot_id,
            "Timestamp": snapshot_time,
            "Trading Pair": trading_pair,
            "Market": market,
            "Mid Price": analysis["Mid Price"],
            "Bid Liquidity": analysis["Bid Liquidity"],
            "Ask Liquidity": analysis["Ask Liquidity"],
            "Total Liquidity": analysis["Total Liquidity"],
            "Spread": analysis["Spread"],
            "Spread %": analysis["Spread %"],
            "Imbalance %": analysis["Imbalance %"],
            "Bid Levels": analysis["Bid Levels"],
            "Ask Levels": analysis["Ask Levels"]

        })

    # --------------------------------------------------------
    # RECORD DETECTED ORDER WALLS
    # --------------------------------------------------------

    for market, data in wall_results.items():

        for wall_type, key in [
            ("BUY", "bid_walls"),
            ("SELL", "ask_walls")
        ]:

            walls = data.get(key, pd.DataFrame())

            if isinstance(walls, list):
                walls = pd.DataFrame(walls)

            if walls.empty:
                continue

            for _, wall in walls.iterrows():

                wall_rows.append({

                    "Snapshot ID": snapshot_id,
                    "Timestamp": snapshot_time,
                    "Trading Pair": trading_pair,
                    "Market": market,
                    "Wall Type": wall_type,
                    "Price": wall["Price"],
                    "Quantity": wall["Quantity"],
                    "Liquidity": wall["Liquidity"],
                    "Distance from Mid (%)": wall["Distance from Mid (%)"]

                })

    # --------------------------------------------------------
    # SAVE MARKET HISTORY
    # --------------------------------------------------------

    market_df = pd.DataFrame(market_rows)

    if not market_df.empty:

        if os.path.exists(market_history_file):

            existing = pd.read_csv(market_history_file)

            existing_keys = set(
                zip(
                    existing["Snapshot ID"],
                    existing["Market"]
                )
            )

            market_df = market_df[
                ~market_df.apply(
                    lambda row: (
                        row["Snapshot ID"],
                        row["Market"]
                    ) in existing_keys,
                    axis=1
                )
            ]

        if not market_df.empty:

            market_df.to_csv(
                market_history_file,
                mode="a",
                header=not os.path.exists(market_history_file),
                index=False
            )

    # --------------------------------------------------------
    # SAVE WALL HISTORY
    # --------------------------------------------------------

    wall_df = pd.DataFrame(wall_rows)

    if not wall_df.empty:

        if os.path.exists(wall_history_file):

            existing = pd.read_csv(wall_history_file)

            existing_keys = set(
                zip(
                    existing["Snapshot ID"],
                    existing["Market"],
                    existing["Wall Type"],
                    existing["Price"]
                )
            )

            wall_df = wall_df[
                ~wall_df.apply(
                    lambda row: (
                        row["Snapshot ID"],
                        row["Market"],
                        row["Wall Type"],
                        row["Price"]
                    ) in existing_keys,
                    axis=1
                )
            ]

        if not wall_df.empty:

            wall_df.to_csv(
                wall_history_file,
                mode="a",
                header=not os.path.exists(wall_history_file),
                index=False
            )

    # --------------------------------------------------------
    # RETURN RECORDING SUMMARY
    # --------------------------------------------------------

    return {

        "Market Records Added": len(market_df),

        "Wall Records Added": len(wall_df),

        "Market History File": market_history_file,

        "Wall History File": wall_history_file

    }


# ============================================================
# 2. LOAD HISTORICAL DATA
# ============================================================

def load_historical_data(
    market_history_file="deep_brain_market_history.csv",
    wall_history_file="deep_brain_wall_history.csv"
):

    if os.path.exists(market_history_file):

        market_history = pd.read_csv(
            market_history_file
        )

    else:

        market_history = pd.DataFrame()

    if os.path.exists(wall_history_file):

        wall_history = pd.read_csv(
            wall_history_file
        )

    else:

        wall_history = pd.DataFrame()

    return market_history, wall_history

# ============================================================
# STAGE 10.6 — HISTORICAL DATA TRACKING
# ============================================================

import os
from datetime import datetime, timezone


# ============================================================
# 1. RECORD HISTORICAL SNAPSHOT
# ============================================================

def record_historical_snapshot(
    trading_pair,
    analyses,
    wall_results,
    snapshot_time,
    market_history_file="deep_brain_market_history.csv",
    wall_history_file="deep_brain_wall_history.csv"
):

    market_rows = []
    wall_rows = []

    snapshot_id = f"{trading_pair}_{snapshot_time}"

    # --------------------------------------------------------
    # RECORD MARKET METRICS
    # --------------------------------------------------------

    for market, analysis in analyses.items():

        market_rows.append({

            "Snapshot ID": snapshot_id,
            "Timestamp": snapshot_time,
            "Trading Pair": trading_pair,
            "Market": market,
            "Mid Price": analysis["Mid Price"],
            "Bid Liquidity": analysis["Bid Liquidity"],
            "Ask Liquidity": analysis["Ask Liquidity"],
            "Total Liquidity": analysis["Total Liquidity"],
            "Spread": analysis["Spread"],
            "Spread %": analysis["Spread %"],
            "Imbalance %": analysis["Imbalance %"],
            "Bid Levels": analysis["Bid Levels"],
            "Ask Levels": analysis["Ask Levels"]

        })

    # --------------------------------------------------------
    # RECORD DETECTED ORDER WALLS
    # --------------------------------------------------------

    for market, data in wall_results.items():

        for wall_type, key in [
            ("BUY", "bid_walls"),
            ("SELL", "ask_walls")
        ]:

            walls = data.get(key, pd.DataFrame())

            if isinstance(walls, list):
                walls = pd.DataFrame(walls)

            if walls.empty:
                continue

            for _, wall in walls.iterrows():

                wall_rows.append({

                    "Snapshot ID": snapshot_id,
                    "Timestamp": snapshot_time,
                    "Trading Pair": trading_pair,
                    "Market": market,
                    "Wall Type": wall_type,
                    "Price": wall["Price"],
                    "Quantity": wall["Quantity"],
                    "Liquidity": wall["Liquidity"],
                    "Distance from Mid (%)": wall["Distance from Mid (%)"]

                })

    # --------------------------------------------------------
    # SAVE MARKET HISTORY
    # --------------------------------------------------------

    market_df = pd.DataFrame(market_rows)

    if not market_df.empty:

        if os.path.exists(market_history_file):

            existing = pd.read_csv(market_history_file)

            existing_keys = set(
                zip(
                    existing["Snapshot ID"],
                    existing["Market"]
                )
            )

            market_df = market_df[
                ~market_df.apply(
                    lambda row: (
                        row["Snapshot ID"],
                        row["Market"]
                    ) in existing_keys,
                    axis=1
                )
            ]

        if not market_df.empty:

            market_df.to_csv(
                market_history_file,
                mode="a",
                header=not os.path.exists(market_history_file),
                index=False
            )

    # --------------------------------------------------------
    # SAVE WALL HISTORY
    # --------------------------------------------------------

    wall_df = pd.DataFrame(wall_rows)

    if not wall_df.empty:

        if os.path.exists(wall_history_file):

            existing = pd.read_csv(wall_history_file)

            existing_keys = set(
                zip(
                    existing["Snapshot ID"],
                    existing["Market"],
                    existing["Wall Type"],
                    existing["Price"]
                )
            )

            wall_df = wall_df[
                ~wall_df.apply(
                    lambda row: (
                        row["Snapshot ID"],
                        row["Market"],
                        row["Wall Type"],
                        row["Price"]
                    ) in existing_keys,
                    axis=1
                )
            ]

        if not wall_df.empty:

            wall_df.to_csv(
                wall_history_file,
                mode="a",
                header=not os.path.exists(wall_history_file),
                index=False
            )

    # --------------------------------------------------------
    # RETURN RECORDING SUMMARY
    # --------------------------------------------------------

    return {

        "Market Records Added": len(market_df),

        "Wall Records Added": len(wall_df),

        "Market History File": market_history_file,

        "Wall History File": wall_history_file

    }


# ============================================================
# 2. LOAD HISTORICAL DATA
# ============================================================

def load_historical_data(
    market_history_file="deep_brain_market_history.csv",
    wall_history_file="deep_brain_wall_history.csv"
):

    if os.path.exists(market_history_file):

        market_history = pd.read_csv(
            market_history_file
        )

    else:

        market_history = pd.DataFrame()

    if os.path.exists(wall_history_file):

        wall_history = pd.read_csv(
            wall_history_file
        )

    else:

        wall_history = pd.DataFrame()

    return market_history, wall_history

# ============================================================
# STAGE 10.7: MARKET INTELLIGENCE DECISION ENGINE
# ============================================================

import numpy as np
import pandas as pd


def build_market_intelligence(market_data, wall_analysis):

    analyses = market_data["analyses"]
    books = market_data["normalized_books"]

    decision_results = {}

    for market, data in analyses.items():

        overall_imbalance = data["Imbalance %"]
        spread_percentage = data["Spread %"]

        # ----------------------------------------------------
        # 1. OVERALL LIQUIDITY SIGNAL
        # ----------------------------------------------------

        if overall_imbalance > 5:
            overall_signal = "BUY-SIDE DOMINANCE"

        elif overall_imbalance < -5:
            overall_signal = "SELL-SIDE DOMINANCE"

        else:
            overall_signal = "BALANCED"

        # ----------------------------------------------------
        # 2. NEAR-PRICE LIQUIDITY
        # ----------------------------------------------------

        book = books[market]

        near_bids = book["bids"].head(10)
        near_asks = book["asks"].head(10)

        near_bid_liquidity = near_bids["Liquidity"].sum()
        near_ask_liquidity = near_asks["Liquidity"].sum()

        near_total = near_bid_liquidity + near_ask_liquidity

        if near_total > 0:

            near_imbalance = (
                (near_bid_liquidity - near_ask_liquidity)
                / near_total
            ) * 100

        else:
            near_imbalance = 0

        if near_imbalance > 5:
            near_signal = "BUY-SIDE DOMINANCE"

        elif near_imbalance < -5:
            near_signal = "SELL-SIDE DOMINANCE"

        else:
            near_signal = "BALANCED"

        # ----------------------------------------------------
        # 3. LIQUIDITY STRUCTURE
        # ----------------------------------------------------

        if overall_signal == near_signal:
            liquidity_structure = "CONSISTENT"

        else:
            liquidity_structure = "CONFLICTING"

        # ----------------------------------------------------
        # 4. SPREAD CONDITION
        # ----------------------------------------------------

        if spread_percentage <= 0.005:
            spread_condition = "TIGHT"

        elif spread_percentage <= 0.05:
            spread_condition = "MODERATE"

        else:
            spread_condition = "WIDE"

        # ----------------------------------------------------
        # 5. CLOSEST ORDER WALLS
        # ----------------------------------------------------

        wall_data = wall_analysis.get(market, {})

        buy_walls = wall_data.get(
            "bid_walls",
            pd.DataFrame()
        )

        sell_walls = wall_data.get(
            "ask_walls",
            pd.DataFrame()
        )

        closest_buy = None
        closest_sell = None

        if not buy_walls.empty:

            closest_buy = buy_walls.sort_values(
                "Distance from Mid (%)"
            ).iloc[0]

        if not sell_walls.empty:

            closest_sell = sell_walls.sort_values(
                "Distance from Mid (%)"
            ).iloc[0]

        buy_distance = (
            closest_buy["Distance from Mid (%)"]
            if closest_buy is not None else np.nan
        )

        sell_distance = (
            closest_sell["Distance from Mid (%)"]
            if closest_sell is not None else np.nan
        )

        # ----------------------------------------------------
        # 6. MARKET DECISION RESULTS
        # ----------------------------------------------------

        decision_results[market] = {

            "Overall Signal": overall_signal,

            # Corrected key to match app_multi_pair.py
            "Near Signal": near_signal,

            # Retain descriptive key for compatibility
            "Near-Price Signal": near_signal,

            "Liquidity Structure": liquidity_structure,

            "Spread Condition": spread_condition,

            "Overall Imbalance %": overall_imbalance,

            "Near Imbalance %": near_imbalance,

            "Buy Wall Count": len(buy_walls),

            "Sell Wall Count": len(sell_walls),

            "Buy Wall Distance %": buy_distance,

            "Sell Wall Distance %": sell_distance

        }

    return decision_results


# ============================================================
# CROSS-MARKET LIQUIDITY AGREEMENT
# ============================================================

def calculate_market_agreement(decision_results, signal_type):

    valid_signal_types = [
        "Overall Signal",
        "Near Signal",
        "Near-Price Signal"
    ]

    if signal_type not in valid_signal_types:
        raise ValueError(
            f"Unsupported signal type: {signal_type}"
        )

    signals = [
        result[signal_type]
        for result in decision_results.values()
        if signal_type in result
    ]

    buy_count = signals.count("BUY-SIDE DOMINANCE")
    sell_count = signals.count("SELL-SIDE DOMINANCE")
    balanced_count = signals.count("BALANCED")

    total = len(signals)

    if total == 0:

        conclusion = "NO MARKET DATA"

    elif buy_count == total:

        conclusion = "UNANIMOUS BUY-SIDE DOMINANCE"

    elif sell_count == total:

        conclusion = "UNANIMOUS SELL-SIDE DOMINANCE"

    elif buy_count > 0 and sell_count > 0:

        conclusion = "CONFLICTING CONDITIONS"

    elif balanced_count == total:

        conclusion = "UNANIMOUSLY BALANCED"

    else:

        conclusion = "MIXED / PARTIAL AGREEMENT"

    return {

        "Buy Dominance": buy_count,

        "Sell Dominance": sell_count,

        "Balanced": balanced_count,

        "Markets Analyzed": total,

        "Conclusion": conclusion

    }


print("Stage 10.7 Market Intelligence functions added successfully.")

# ============================================================
# STAGE 10.7: MARKET INTELLIGENCE DECISION ENGINE
# ============================================================

import numpy as np
import pandas as pd


def build_market_intelligence(market_data, wall_analysis):

    analyses = market_data["analyses"]
    books = market_data["normalized_books"]

    decision_results = {}

    for market, data in analyses.items():

        overall_imbalance = data["Imbalance %"]
        spread_percentage = data["Spread %"]

        # ----------------------------------------------------
        # 1. OVERALL LIQUIDITY SIGNAL
        # ----------------------------------------------------

        if overall_imbalance > 5:
            overall_signal = "BUY-SIDE DOMINANCE"

        elif overall_imbalance < -5:
            overall_signal = "SELL-SIDE DOMINANCE"

        else:
            overall_signal = "BALANCED"

        # ----------------------------------------------------
        # 2. NEAR-PRICE LIQUIDITY
        # ----------------------------------------------------

        book = books[market]

        near_bids = book["bids"].head(10)
        near_asks = book["asks"].head(10)

        near_bid_liquidity = near_bids["Liquidity"].sum()
        near_ask_liquidity = near_asks["Liquidity"].sum()

        near_total = near_bid_liquidity + near_ask_liquidity

        if near_total > 0:

            near_imbalance = (
                (near_bid_liquidity - near_ask_liquidity)
                / near_total
            ) * 100

        else:
            near_imbalance = 0

        if near_imbalance > 5:
            near_signal = "BUY-SIDE DOMINANCE"

        elif near_imbalance < -5:
            near_signal = "SELL-SIDE DOMINANCE"

        else:
            near_signal = "BALANCED"

        # ----------------------------------------------------
        # 3. LIQUIDITY STRUCTURE
        # ----------------------------------------------------

        if overall_signal == near_signal:
            liquidity_structure = "CONSISTENT"

        else:
            liquidity_structure = "CONFLICTING"

        # ----------------------------------------------------
        # 4. SPREAD CONDITION
        # ----------------------------------------------------

        if spread_percentage <= 0.005:
            spread_condition = "TIGHT"

        elif spread_percentage <= 0.05:
            spread_condition = "MODERATE"

        else:
            spread_condition = "WIDE"

        # ----------------------------------------------------
        # 5. CLOSEST ORDER WALLS
        # ----------------------------------------------------

        wall_data = wall_analysis.get(market, {})

        buy_walls = wall_data.get(
            "bid_walls",
            pd.DataFrame()
        )

        sell_walls = wall_data.get(
            "ask_walls",
            pd.DataFrame()
        )

        closest_buy = None
        closest_sell = None

        if not buy_walls.empty:

            closest_buy = buy_walls.sort_values(
                "Distance from Mid (%)"
            ).iloc[0]

        if not sell_walls.empty:

            closest_sell = sell_walls.sort_values(
                "Distance from Mid (%)"
            ).iloc[0]

        buy_distance = (
            closest_buy["Distance from Mid (%)"]
            if closest_buy is not None else np.nan
        )

        sell_distance = (
            closest_sell["Distance from Mid (%)"]
            if closest_sell is not None else np.nan
        )

        # ----------------------------------------------------
        # 6. MARKET DECISION RESULTS
        # ----------------------------------------------------

        decision_results[market] = {

            "Overall Signal": overall_signal,

            # Corrected key to match app_multi_pair.py
            "Near Signal": near_signal,

            # Retain descriptive key for compatibility
            "Near-Price Signal": near_signal,

            "Liquidity Structure": liquidity_structure,

            "Spread Condition": spread_condition,

            "Overall Imbalance %": overall_imbalance,

            "Near Imbalance %": near_imbalance,

            "Buy Wall Count": len(buy_walls),

            "Sell Wall Count": len(sell_walls),

            "Buy Wall Distance %": buy_distance,

            "Sell Wall Distance %": sell_distance

        }

    return decision_results


# ============================================================
# CROSS-MARKET LIQUIDITY AGREEMENT
# ============================================================

def calculate_market_agreement(decision_results, signal_type):

    valid_signal_types = [
        "Overall Signal",
        "Near Signal",
        "Near-Price Signal"
    ]

    if signal_type not in valid_signal_types:
        raise ValueError(
            f"Unsupported signal type: {signal_type}"
        )

    signals = [
        result[signal_type]
        for result in decision_results.values()
        if signal_type in result
    ]

    buy_count = signals.count("BUY-SIDE DOMINANCE")
    sell_count = signals.count("SELL-SIDE DOMINANCE")
    balanced_count = signals.count("BALANCED")

    total = len(signals)

    if total == 0:

        conclusion = "NO MARKET DATA"

    elif buy_count == total:

        conclusion = "UNANIMOUS BUY-SIDE DOMINANCE"

    elif sell_count == total:

        conclusion = "UNANIMOUS SELL-SIDE DOMINANCE"

    elif buy_count > 0 and sell_count > 0:

        conclusion = "CONFLICTING CONDITIONS"

    elif balanced_count == total:

        conclusion = "UNANIMOUSLY BALANCED"

    else:

        conclusion = "MIXED / PARTIAL AGREEMENT"

    return {

        "Buy Dominance": buy_count,

        "Sell Dominance": sell_count,

        "Balanced": balanced_count,

        "Markets Analyzed": total,

        "Conclusion": conclusion

    }


print("Stage 10.7 Market Intelligence functions added successfully.")

# ============================================================
# STAGE 10.7: MARKET INTELLIGENCE DECISION ENGINE
# ============================================================

import numpy as np
import pandas as pd


def build_market_intelligence(market_data, wall_analysis):

    analyses = market_data["analyses"]
    books = market_data["normalized_books"]

    decision_results = {}

    for market, data in analyses.items():

        overall_imbalance = data["Imbalance %"]
        spread_percentage = data["Spread %"]

        # ----------------------------------------------------
        # 1. OVERALL LIQUIDITY SIGNAL
        # ----------------------------------------------------

        if overall_imbalance > 5:
            overall_signal = "BUY-SIDE DOMINANCE"

        elif overall_imbalance < -5:
            overall_signal = "SELL-SIDE DOMINANCE"

        else:
            overall_signal = "BALANCED"

        # ----------------------------------------------------
        # 2. NEAR-PRICE LIQUIDITY
        # ----------------------------------------------------

        book = books[market]

        near_bids = book["bids"].head(10)
        near_asks = book["asks"].head(10)

        near_bid_liquidity = near_bids["Liquidity"].sum()
        near_ask_liquidity = near_asks["Liquidity"].sum()

        near_total = near_bid_liquidity + near_ask_liquidity

        if near_total > 0:

            near_imbalance = (
                (near_bid_liquidity - near_ask_liquidity)
                / near_total
            ) * 100

        else:
            near_imbalance = 0

        if near_imbalance > 5:
            near_signal = "BUY-SIDE DOMINANCE"

        elif near_imbalance < -5:
            near_signal = "SELL-SIDE DOMINANCE"

        else:
            near_signal = "BALANCED"

        # ----------------------------------------------------
        # 3. LIQUIDITY STRUCTURE
        # ----------------------------------------------------

        if overall_signal == near_signal:
            liquidity_structure = "CONSISTENT"

        else:
            liquidity_structure = "CONFLICTING"

        # ----------------------------------------------------
        # 4. SPREAD CONDITION
        # ----------------------------------------------------

        if spread_percentage <= 0.005:
            spread_condition = "TIGHT"

        elif spread_percentage <= 0.05:
            spread_condition = "MODERATE"

        else:
            spread_condition = "WIDE"

        # ----------------------------------------------------
        # 5. CLOSEST ORDER WALLS
        # ----------------------------------------------------

        wall_data = wall_analysis.get(market, {})

        buy_walls = wall_data.get(
            "bid_walls",
            pd.DataFrame()
        )

        sell_walls = wall_data.get(
            "ask_walls",
            pd.DataFrame()
        )

        closest_buy = None
        closest_sell = None

        if not buy_walls.empty:

            closest_buy = buy_walls.sort_values(
                "Distance from Mid (%)"
            ).iloc[0]

        if not sell_walls.empty:

            closest_sell = sell_walls.sort_values(
                "Distance from Mid (%)"
            ).iloc[0]

        buy_distance = (
            closest_buy["Distance from Mid (%)"]
            if closest_buy is not None else np.nan
        )

        sell_distance = (
            closest_sell["Distance from Mid (%)"]
            if closest_sell is not None else np.nan
        )

        # ----------------------------------------------------
        # 6. MARKET DECISION RESULTS
        # ----------------------------------------------------

        decision_results[market] = {

            "Overall Signal": overall_signal,

            # Corrected key to match app_multi_pair.py
            "Near Signal": near_signal,

            # Retain descriptive key for compatibility
            "Near-Price Signal": near_signal,

            "Liquidity Structure": liquidity_structure,

            "Spread Condition": spread_condition,

            "Overall Imbalance %": overall_imbalance,

            "Near Imbalance %": near_imbalance,

            "Buy Wall Count": len(buy_walls),

            "Sell Wall Count": len(sell_walls),

            "Buy Wall Distance %": buy_distance,

            "Sell Wall Distance %": sell_distance

        }

    return decision_results


# ============================================================
# CROSS-MARKET LIQUIDITY AGREEMENT
# ============================================================

def calculate_market_agreement(decision_results, signal_type):

    valid_signal_types = [
        "Overall Signal",
        "Near Signal",
        "Near-Price Signal"
    ]

    if signal_type not in valid_signal_types:
        raise ValueError(
            f"Unsupported signal type: {signal_type}"
        )

    signals = [
        result[signal_type]
        for result in decision_results.values()
        if signal_type in result
    ]

    buy_count = signals.count("BUY-SIDE DOMINANCE")
    sell_count = signals.count("SELL-SIDE DOMINANCE")
    balanced_count = signals.count("BALANCED")

    total = len(signals)

    if total == 0:

        conclusion = "NO MARKET DATA"

    elif buy_count == total:

        conclusion = "UNANIMOUS BUY-SIDE DOMINANCE"

    elif sell_count == total:

        conclusion = "UNANIMOUS SELL-SIDE DOMINANCE"

    elif buy_count > 0 and sell_count > 0:

        conclusion = "CONFLICTING CONDITIONS"

    elif balanced_count == total:

        conclusion = "UNANIMOUSLY BALANCED"

    else:

        conclusion = "MIXED / PARTIAL AGREEMENT"

    return {

        "Buy Dominance": buy_count,

        "Sell Dominance": sell_count,

        "Balanced": balanced_count,

        "Markets Analyzed": total,

        "Conclusion": conclusion

    }


print("Stage 10.7 Market Intelligence functions added successfully.")

# ============================================================
# STAGE 10.7 — HISTORICAL MARKET TREND ANALYSIS
# ============================================================

def analyze_market_history(
    market_history,
    trading_pair,
    market=None
):

    if market_history.empty:
        return pd.DataFrame()

    history = market_history[
        market_history["Trading Pair"] == trading_pair
    ].copy()

    if market is not None:
        history = history[
            history["Market"] == market
        ]

    if history.empty:
        return pd.DataFrame()

    history["Timestamp"] = pd.to_datetime(
        history["Timestamp"],
        utc=True
    )

    history = history.sort_values("Timestamp")

    results = []

    for market_name, group in history.groupby("Market"):

        group = group.sort_values("Timestamp")

        first = group.iloc[0]
        latest = group.iloc[-1]

        def percentage_change(old, new):

            if old == 0:
                return None

            return ((new - old) / abs(old)) * 100

        results.append({

            "Market": market_name,

            "Observations": len(group),

            "First Mid Price": first["Mid Price"],

            "Latest Mid Price": latest["Mid Price"],

            "Price Change %": percentage_change(
                first["Mid Price"],
                latest["Mid Price"]
            ),

            "Bid Liquidity Change %": percentage_change(
                first["Bid Liquidity"],
                latest["Bid Liquidity"]
            ),

            "Ask Liquidity Change %": percentage_change(
                first["Ask Liquidity"],
                latest["Ask Liquidity"]
            ),

            "Imbalance Change": (
                latest["Imbalance %"]
                - first["Imbalance %"]
            ),

            "Latest Imbalance %": latest["Imbalance %"],

            "Latest Spread": latest["Spread"]

        })

    return pd.DataFrame(results)


# ============================================================
# STAGE 10.7 — ORDER WALL PERSISTENCE ANALYSIS
# ============================================================

def analyze_wall_persistence(
    wall_history,
    trading_pair,
    tolerance_pct=0.05
):

    if wall_history.empty:
        return pd.DataFrame()

    history = wall_history[
        wall_history["Trading Pair"] == trading_pair
    ].copy()

    if history.empty:
        return pd.DataFrame()

    history["Timestamp"] = pd.to_datetime(
        history["Timestamp"],
        utc=True
    )

    results = []

    for (market, wall_type), group in history.groupby(
        ["Market", "Wall Type"]
    ):

        group = group.sort_values("Price").copy()

        clusters = []

        for _, row in group.iterrows():

            matched = False

            for cluster in clusters:

                reference_price = cluster["Reference Price"]

                difference_pct = (
                    abs(row["Price"] - reference_price)
                    / reference_price
                ) * 100

                if difference_pct <= tolerance_pct:

                    cluster["Rows"].append(row)

                    cluster["Reference Price"] = (
                        sum(
                            item["Price"]
                            for item in cluster["Rows"]
                        ) / len(cluster["Rows"])
                    )

                    matched = True
                    break

            if not matched:

                clusters.append({

                    "Reference Price": row["Price"],

                    "Rows": [row]

                })

        total_snapshots = group["Snapshot ID"].nunique()

        for cluster in clusters:

            rows = cluster["Rows"]

            snapshot_count = len(
                set(
                    row["Snapshot ID"]
                    for row in rows
                )
            )

            if snapshot_count < 2:
                continue

            average_price = sum(
                row["Price"] for row in rows
            ) / len(rows)

            results.append({

                "Market": market,

                "Wall Type": wall_type,

                "Average Price": average_price,

                "Observations": len(rows),

                "Snapshots Detected": snapshot_count,

                "Total Snapshots": total_snapshots,

                "Persistence %": (
                    snapshot_count / total_snapshots
                ) * 100,

                "Average Liquidity": sum(
                    row["Liquidity"] for row in rows
                ) / len(rows)

            })

    return pd.DataFrame(results)
