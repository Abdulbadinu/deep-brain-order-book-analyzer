
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import importlib
import market_engine

from datetime import datetime, timezone


# ============================================================
# 1. APPLICATION CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Deep Brain Order Book Analyzer",
    page_icon="📊",
    layout="wide"
)

st.title("Deep Brain Order Book Analyzer")

st.caption(
    "An independent project for the Astarter community."
)


# ============================================================
# 2. MARKET DATA LOADING AND HISTORICAL RECORDING
# ============================================================

@st.cache_data(ttl=15, show_spinner=False)
def load_market_data(pair):

    importlib.reload(market_engine)

    result = market_engine.retrieve_market_data(pair)

    wall_analysis = market_engine.analyze_order_walls(
        result["normalized_books"]
    )

    snapshot_time = datetime.now(timezone.utc).isoformat()

    history_recording = market_engine.record_historical_snapshot(
        trading_pair=pair,
        analyses=result["analyses"],
        wall_results=wall_analysis,
        snapshot_time=snapshot_time
    )

    result["wall_analysis"] = wall_analysis

    result["history_recording"] = history_recording

    result["snapshot_time"] = snapshot_time

    return result


# ============================================================
# 3. SIDEBAR NAVIGATION
# ============================================================

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Section",
    [
        "Market Overview",
        "Liquidity Analysis",
        "Order Wall Monitor",
        "Market Intelligence",
        "Historical Analysis",
        "Reports"
    ]
)


# ============================================================
# 4. MARKET SELECTION
# ============================================================

st.sidebar.divider()

st.sidebar.subheader("Market Selection")

available_pairs = list(market_engine.MARKETS.keys())

trading_pair = st.sidebar.selectbox(
    "Select Trading Pair",
    available_pairs
)

if st.sidebar.button(
    "Refresh Market Data",
    use_container_width=True
):

    load_market_data.clear()

    st.rerun()


# ============================================================
# 5. LOAD MARKET DATA
# ============================================================

with st.spinner("Retrieving market data..."):

    result = load_market_data(trading_pair)


analyses = result.get("analyses", {})

books = result.get("normalized_books", {})

statuses = result.get("statuses", {})

wall_results = result.get("wall_analysis", {})

available_markets = list(analyses.keys())

snapshot_time = result.get("snapshot_time")


# ============================================================
# 6. COMMON HELPER FUNCTIONS
# ============================================================

def format_number(value, decimals=2):

    try:

        if pd.isna(value):
            return "N/A"

        return f"{float(value):,.{decimals}f}"

    except (TypeError, ValueError):

        return "N/A"


def get_quote_currency(pair):

    return pair.split("/")[-1]


quote_currency = get_quote_currency(trading_pair)


def format_currency(value, pair, decimals=2):

    currency = get_quote_currency(pair)

    return f"{format_number(value, decimals)} {currency}"


def get_snapshot_label():

    if snapshot_time is None:
        return "Snapshot time unavailable"

    try:

        timestamp = pd.to_datetime(
            snapshot_time,
            utc=True
        )

        return (
            "Snapshot retrieved: "
            + timestamp.strftime("%d %b %Y, %H:%M:%S UTC")
        )

    except Exception:

        return "Snapshot time unavailable"


def display_empty_message():

    st.info(
        "No market data is currently available. "
        "Please refresh market data."
    )


def get_status_label(status):

    status_text = str(status).upper()

    if "SUCCESS" in status_text:

        return "Available"

    return "Unavailable"


def prepare_report_dataframe(dataframe):

    report = dataframe.copy()

    numeric_columns = report.select_dtypes(
        include="number"
    ).columns

    for column in numeric_columns:

        if "%" in column:

            report[column] = report[column].round(6)

        else:

            report[column] = report[column].round(4)

    return report


def build_wall_dataframe(wall_data):

    frames = []

    for market, data in wall_data.items():

        for wall_type, key in [
            ("BUY", "bid_walls"),
            ("SELL", "ask_walls")
        ]:

            walls = data.get(key, [])

            if isinstance(walls, pd.DataFrame):

                frame = walls.copy()

            else:

                frame = pd.DataFrame(walls)

            if not frame.empty:

                frame["Market"] = market

                frame["Wall Type"] = wall_type

                frames.append(frame)

    if frames:

        return pd.concat(
            frames,
            ignore_index=True
        )

    return pd.DataFrame()


def add_currency_information(dataframe, pair):

    dataframe = dataframe.copy()

    dataframe["Quote Currency"] = get_quote_currency(pair)

    return dataframe


def display_snapshot_information():

    st.caption(get_snapshot_label())


def display_market_interpretation(imbalance):

    if pd.isna(imbalance):

        st.info("Liquidity interpretation unavailable.")

    elif imbalance > 5:

        st.success(
            "Buy-side liquidity dominance: "
            "the retrieved order book contains more bid liquidity."
        )

    elif imbalance < -5:

        st.warning(
            "Sell-side liquidity dominance: "
            "the retrieved order book contains more ask liquidity."
        )

    else:

        st.info(
            "Relatively balanced liquidity: "
            "buy-side and sell-side liquidity are comparatively close."
        )


# ============================================================
# 7. TECHNICAL INFORMATION
# ============================================================

with st.expander("Technical Information"):

    st.subheader("Technical Information & Data Limitations")

    st.write(
        "Deep Brain Order Book Analyzer retrieves market data "
        "through third-party exchange APIs."
    )

    st.write(
        "**Independent order books:** Each exchange maintains "
        "its own order book. Liquidity is analyzed separately "
        "and is never combined across exchanges."
    )

    st.write(
        "**Market denomination:** USD and USDT trading pairs "
        "are treated as separate markets."
    )

    st.write(
        "**Data retrieval:** The application uses REST API "
        "snapshots. Data from different exchanges may not "
        "represent exactly the same moment."
    )

    st.write(
        "**Historical records:** Observations are recorded "
        "when fresh market data is retrieved. Historical "
        "storage depends on the active runtime environment."
    )

    st.write(
        "**Market intelligence:** Analysis describes observed "
        "liquidity conditions and order-book structure. "
        "It does not predict future prices or guarantee "
        "trading outcomes."
    )


# ============================================================
# 8. MARKET OVERVIEW
# ============================================================

if page == "Market Overview":

    st.header("Market Overview")

    st.write(
        f"Selected Trading Pair: **{trading_pair}**"
    )

    display_snapshot_information()

    if not analyses:

        display_empty_message()

    else:

        # ----------------------------------------------------
        # MARKET COMPARISON
        # ----------------------------------------------------

        st.subheader("Market Comparison")

        overview_rows = []

        for market, metrics in analyses.items():

            overview_rows.append({

                "Market": market,

                "Mid Price": metrics.get("Mid Price"),

                "Best Bid": metrics.get("Best Bid"),

                "Best Ask": metrics.get("Best Ask"),

                "Spread": metrics.get("Spread"),

                "Spread %": metrics.get("Spread %"),

                "Bid Liquidity": metrics.get("Bid Liquidity"),

                "Ask Liquidity": metrics.get("Ask Liquidity"),

                "Total Liquidity": metrics.get("Total Liquidity"),

                "Imbalance %": metrics.get("Imbalance %"),

                "Quote Currency": quote_currency

            })

        overview_df = pd.DataFrame(overview_rows)

        st.dataframe(
            overview_df,
            use_container_width=True,
            hide_index=True,
            column_config={

                "Mid Price": st.column_config.NumberColumn(
                    format="%.4f"
                ),

                "Best Bid": st.column_config.NumberColumn(
                    format="%.4f"
                ),

                "Best Ask": st.column_config.NumberColumn(
                    format="%.4f"
                ),

                "Spread": st.column_config.NumberColumn(
                    format="%.4f"
                ),

                "Spread %": st.column_config.NumberColumn(
                    format="%.6f%%"
                ),

                "Bid Liquidity": st.column_config.NumberColumn(
                    format="%.2f"
                ),

                "Ask Liquidity": st.column_config.NumberColumn(
                    format="%.2f"
                ),

                "Total Liquidity": st.column_config.NumberColumn(
                    format="%.2f"
                ),

                "Imbalance %": st.column_config.NumberColumn(
                    format="%.2f%%"
                )

            }
        )

        # ----------------------------------------------------
        # DETAILED MARKET OVERVIEW
        # ----------------------------------------------------

        selected_market = st.selectbox(
            "Select Market for Detailed Overview",
            available_markets
        )

        metrics = analyses[selected_market]

        st.divider()

        st.subheader(selected_market)

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Mid Price",
            format_currency(
                metrics.get("Mid Price"),
                trading_pair,
                4
            )
        )

        col2.metric(
            "Spread",
            format_currency(
                metrics.get("Spread"),
                trading_pair,
                4
            )
        )

        col3.metric(
            "Spread %",
            f"{format_number(metrics.get('Spread %'), 6)}%"
        )

        col4, col5, col6 = st.columns(3)

        col4.metric(
            "Bid Liquidity",
            format_currency(
                metrics.get("Bid Liquidity"),
                trading_pair
            )
        )

        col5.metric(
            "Ask Liquidity",
            format_currency(
                metrics.get("Ask Liquidity"),
                trading_pair
            )
        )

        col6.metric(
            "Liquidity Imbalance",
            f"{format_number(metrics.get('Imbalance %'))}%"
        )

        display_market_interpretation(
            metrics.get("Imbalance %")
        )

        # ----------------------------------------------------
        # DATA AVAILABILITY
        # ----------------------------------------------------

        st.divider()

        st.subheader("Data Availability")

        status_rows = []

        for market, status in statuses.items():

            status_rows.append({

                "Market": market,

                "Availability": get_status_label(status)

            })

        if status_rows:

            st.dataframe(
                pd.DataFrame(status_rows),
                use_container_width=True,
                hide_index=True
            )


# ============================================================
# 9. LIQUIDITY ANALYSIS
# ============================================================

elif page == "Liquidity Analysis":

    st.header("Liquidity Analysis")

    display_snapshot_information()

    if not books:

        display_empty_message()

    else:

        selected_market = st.selectbox(
            "Select Market",
            list(books.keys())
        )

        book = books[selected_market]

        bids = book["bids"].copy()

        asks = book["asks"].copy()

        metrics = analyses[selected_market]

        # ----------------------------------------------------
        # LIQUIDITY METRICS
        # ----------------------------------------------------

        st.subheader("Liquidity Metrics")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Buy-Side Liquidity",
            format_currency(
                metrics.get("Bid Liquidity"),
                trading_pair
            )
        )

        col2.metric(
            "Sell-Side Liquidity",
            format_currency(
                metrics.get("Ask Liquidity"),
                trading_pair
            )
        )

        col3.metric(
            "Total Liquidity",
            format_currency(
                metrics.get("Total Liquidity"),
                trading_pair
            )
        )

        col4, col5, col6 = st.columns(3)

        col4.metric(
            "Bid Levels",
            metrics.get("Bid Levels", 0)
        )

        col5.metric(
            "Ask Levels",
            metrics.get("Ask Levels", 0)
        )

        col6.metric(
            "Imbalance",
            f"{format_number(metrics.get('Imbalance %'))}%"
        )

        display_market_interpretation(
            metrics.get("Imbalance %")
        )

        # ----------------------------------------------------
        # ORDER BOOK DEPTH
        # ----------------------------------------------------

        st.divider()

        st.subheader("Order Book Depth")

        bid_depth = bids.sort_values(
            "Price",
            ascending=False
        ).copy()

        ask_depth = asks.sort_values(
            "Price",
            ascending=True
        ).copy()

        bid_depth["Cumulative Liquidity"] = (
            bid_depth["Liquidity"].cumsum()
        )

        ask_depth["Cumulative Liquidity"] = (
            ask_depth["Liquidity"].cumsum()
        )

        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=bid_depth["Price"],
                y=bid_depth["Cumulative Liquidity"],
                mode="lines",
                name="Buy-Side Depth",
                fill="tozeroy"
            )
        )

        fig.add_trace(
            go.Scatter(
                x=ask_depth["Price"],
                y=ask_depth["Cumulative Liquidity"],
                mode="lines",
                name="Sell-Side Depth",
                fill="tozeroy"
            )
        )

        fig.update_layout(
            title=f"{trading_pair} - {selected_market}",
            xaxis_title=f"Price ({quote_currency})",
            yaxis_title=f"Cumulative Liquidity ({quote_currency})",
            height=500,
            hovermode="x unified"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.caption(
            "The depth chart shows cumulative order-book liquidity "
            "across the retrieved price levels."
        )

        # ----------------------------------------------------
        # LIQUIDITY DISTRIBUTION
        # ----------------------------------------------------

        st.divider()

        st.subheader("Liquidity Distribution")

        distribution = pd.DataFrame({

            "Side": [
                "Buy-Side",
                "Sell-Side"
            ],

            "Liquidity": [
                metrics.get("Bid Liquidity", 0),
                metrics.get("Ask Liquidity", 0)
            ]

        })

        fig = go.Figure()

        fig.add_trace(
            go.Bar(
                x=distribution["Side"],
                y=distribution["Liquidity"],
                text=[
                    format_number(value)
                    for value in distribution["Liquidity"]
                ],
                textposition="auto"
            )
        )

        fig.update_layout(
            title=f"Liquidity Distribution - {selected_market}",
            xaxis_title="Order Book Side",
            yaxis_title=f"Liquidity ({quote_currency})",
            height=400
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        # ----------------------------------------------------
        # ORDER BOOK LEVELS
        # ----------------------------------------------------

        with st.expander("View Individual Order Book Levels"):

            st.write("Buy-side order book")

            st.dataframe(
                bids,
                use_container_width=True,
                hide_index=True
            )

            st.write("Sell-side order book")

            st.dataframe(
                asks,
                use_container_width=True,
                hide_index=True
            )


# ============================================================
# 10. ORDER WALL MONITOR
# ============================================================

elif page == "Order Wall Monitor":

    st.header("Order Wall Monitor")

    display_snapshot_information()

    if not wall_results:

        display_empty_message()

    else:

        selected_market = st.selectbox(
            "Select Market",
            list(wall_results.keys())
        )

        market_walls = wall_results[selected_market]

        buy_walls = market_walls.get(
            "bid_walls",
            pd.DataFrame()
        )

        sell_walls = market_walls.get(
            "ask_walls",
            pd.DataFrame()
        )

        if not isinstance(buy_walls, pd.DataFrame):

            buy_walls = pd.DataFrame(buy_walls)

        if not isinstance(sell_walls, pd.DataFrame):

            sell_walls = pd.DataFrame(sell_walls)

        # ----------------------------------------------------
        # WALL COUNTS
        # ----------------------------------------------------

        buy_count = market_walls.get(
            "buy_wall_count",
            len(buy_walls)
        )

        sell_count = market_walls.get(
            "sell_wall_count",
            len(sell_walls)
        )

        col1, col2 = st.columns(2)

        col1.metric(
            "Buy Walls Detected",
            buy_count
        )

        col2.metric(
            "Sell Walls Detected",
            sell_count
        )

        # ----------------------------------------------------
        # BUY WALLS
        # ----------------------------------------------------

        st.divider()

        st.subheader("Buy-Side Order Walls")

        if not buy_walls.empty:

            buy_display = buy_walls.copy()

            if "Price" in buy_display.columns:

                buy_display = buy_display.sort_values(
                    "Liquidity",
                    ascending=False
                )

            st.dataframe(
                buy_display,
                use_container_width=True,
                hide_index=True
            )

        else:

            st.info("No buy walls detected in this snapshot.")

        # ----------------------------------------------------
        # SELL WALLS
        # ----------------------------------------------------

        st.divider()

        st.subheader("Sell-Side Order Walls")

        if not sell_walls.empty:

            sell_display = sell_walls.copy()

            if "Liquidity" in sell_display.columns:

                sell_display = sell_display.sort_values(
                    "Liquidity",
                    ascending=False
                )

            st.dataframe(
                sell_display,
                use_container_width=True,
                hide_index=True
            )

        else:

            st.info("No sell walls detected in this snapshot.")

        # ----------------------------------------------------
        # WALL SUMMARY
        # ----------------------------------------------------

        st.divider()

        st.subheader("Order Wall Summary")

        buy_liquidity = market_walls.get(
            "buy_wall_liquidity",
            0
        )

        sell_liquidity = market_walls.get(
            "sell_wall_liquidity",
            0
        )

        summary = pd.DataFrame([

            {
                "Wall Type": "Buy Walls",
                "Count": buy_count,
                "Total Liquidity": buy_liquidity
            },

            {
                "Wall Type": "Sell Walls",
                "Count": sell_count,
                "Total Liquidity": sell_liquidity
            }

        ])

        st.dataframe(
            summary,
            use_container_width=True,
            hide_index=True
        )

        # ----------------------------------------------------
        # DETECTION EXPLANATION
        # ----------------------------------------------------

        with st.expander("How Order Walls Are Detected"):

            st.write(
                "Order walls are identified using order quantity "
                "and liquidity thresholds."
            )

            st.write(
                "The detection process considers unusually large "
                "orders relative to the retrieved order book."
            )

            st.write(
                "The current detection method uses percentile-based "
                "thresholds and minimum size multipliers."
            )

            st.warning(
                "Detected walls represent visible orders in a "
                "snapshot. They may change, disappear or be cancelled."
            )


# ============================================================
# 11. MARKET INTELLIGENCE
# ============================================================

elif page == "Market Intelligence":

    st.header("Market Intelligence")

    display_snapshot_information()

    if not analyses:

        display_empty_message()

    else:

        decision_results = market_engine.build_market_intelligence(
            result,
            wall_results
        )

        overall_agreement = market_engine.calculate_market_agreement(
            decision_results,
            "Overall Signal"
        )

        near_agreement = market_engine.calculate_market_agreement(
            decision_results,
            "Near Signal"
        )

        # ----------------------------------------------------
        # DECISION TABLE
        # ----------------------------------------------------

        st.subheader("Market Decision Overview")

        decision_rows = []

        for market, data in decision_results.items():

            decision_rows.append({

                "Market": market,

                "Overall Signal": data.get(
                    "Overall Signal"
                ),

                "Near-Price Signal": data.get(
                    "Near Signal",
                    data.get("Near-Price Signal")
                ),

                "Liquidity Structure": data.get(
                    "Liquidity Structure"
                ),

                "Spread Condition": data.get(
                    "Spread Condition"
                ),

                "Buy Walls": data.get(
                    "Buy Wall Count"
                ),

                "Sell Walls": data.get(
                    "Sell Wall Count"
                ),

                "Closest Buy Wall Distance %": data.get(
                    "Buy Wall Distance %"
                ),

                "Closest Sell Wall Distance %": data.get(
                    "Sell Wall Distance %"
                )

            })

        decision_df = pd.DataFrame(decision_rows)

        st.dataframe(
            decision_df,
            use_container_width=True,
            hide_index=True
        )

        # ----------------------------------------------------
        # CROSS-MARKET AGREEMENT
        # ----------------------------------------------------

        st.divider()

        st.subheader("Cross-Market Agreement")

        col1, col2 = st.columns(2)

        col1.metric(
            "Overall Agreement",
            overall_agreement.get(
                "Conclusion",
                "N/A"
            )
        )

        col2.metric(
            "Near-Price Agreement",
            near_agreement.get(
                "Conclusion",
                "N/A"
            )
        )

        st.write(
            f"**Markets assessed:** "
            f"{overall_agreement.get('Markets Analyzed', 0)}"
        )

        # Correct keys from market_engine.py

        overall_buy = overall_agreement.get(
            "Buy Dominance",
            0
        )

        overall_sell = overall_agreement.get(
            "Sell Dominance",
            0
        )

        overall_balanced = overall_agreement.get(
            "Balanced",
            0
        )

        near_buy = near_agreement.get(
            "Buy Dominance",
            0
        )

        near_sell = near_agreement.get(
            "Sell Dominance",
            0
        )

        near_balanced = near_agreement.get(
            "Balanced",
            0
        )

        st.subheader("Overall Signal Distribution")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Buy-Dominant Markets",
            overall_buy
        )

        col2.metric(
            "Sell-Dominant Markets",
            overall_sell
        )

        col3.metric(
            "Balanced Markets",
            overall_balanced
        )

        st.subheader("Near-Price Signal Distribution")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Buy-Dominant Markets",
            near_buy
        )

        col2.metric(
            "Sell-Dominant Markets",
            near_sell
        )

        col3.metric(
            "Balanced Markets",
            near_balanced
        )

        # ----------------------------------------------------
        # MARKET ASSESSMENT
        # ----------------------------------------------------

        st.divider()

        st.subheader("Market Assessment")

        selected_market = st.selectbox(
            "Select Market for Detailed Intelligence",
            list(decision_results.keys())
        )

        selected = decision_results[selected_market]

        col1, col2 = st.columns(2)

        col1.metric(
            "Overall Signal",
            selected.get(
                "Overall Signal",
                "N/A"
            )
        )

        col2.metric(
            "Near-Price Signal",
            selected.get(
                "Near Signal",
                selected.get("Near-Price Signal", "N/A")
            )
        )

        st.write(
            f"**Liquidity Structure:** "
            f"{selected.get('Liquidity Structure', 'N/A')}"
        )

        st.write(
            f"**Spread Condition:** "
            f"{selected.get('Spread Condition', 'N/A')}"
        )

        col1, col2 = st.columns(2)

        col1.metric(
            "Buy Wall Count",
            selected.get("Buy Wall Count", 0)
        )

        col2.metric(
            "Sell Wall Count",
            selected.get("Sell Wall Count", 0)
        )

        st.write(
            "**Closest Buy Wall Distance:** "
            + format_number(
                selected.get("Buy Wall Distance %"),
                4
            )
            + "%"
        )

        st.write(
            "**Closest Sell Wall Distance:** "
            + format_number(
                selected.get("Sell Wall Distance %"),
                4
            )
            + "%"
        )

        st.info(
            "These assessments describe observed order-book "
            "conditions. They are not price predictions or "
            "trading recommendations."
        )
# ============================================================
# 12. HISTORICAL ANALYSIS
# ============================================================

elif page == "Historical Analysis":

    st.header("Historical Analysis")

    market_history, wall_history = (
        market_engine.load_historical_data()
    )

    if market_history.empty:

        st.info(
            "No historical market observations are available yet. "
            "Refresh market data to record new observations."
        )

    else:

        st.subheader("Historical Market Observations")

        available_history_pairs = sorted(
            market_history["Trading Pair"].dropna().unique()
        )

        history_pair = st.selectbox(
            "Select Historical Trading Pair",
            available_history_pairs,
            key="history_pair"
        )

        pair_history = market_history[
            market_history["Trading Pair"] == history_pair
        ].copy()

        pair_history["Timestamp"] = pd.to_datetime(
            pair_history["Timestamp"],
            errors="coerce",
            utc=True
        )

        pair_history = pair_history.dropna(
            subset=["Timestamp"]
        )

        if pair_history.empty:

            st.info(
                "No valid historical timestamps are available."
            )

        else:

            st.metric(
                "Recorded Observations",
                len(pair_history)
            )

            historical_markets = sorted(
                pair_history["Market"].dropna().unique()
            )

            selected_history_market = st.selectbox(
                "Select Market",
                historical_markets,
                key="history_market"
            )

            market_summary = market_engine.analyze_market_history(
                market_history,
                history_pair,
                selected_history_market
            )

            st.divider()

            st.subheader("Market Performance")

            if not market_summary.empty:

                st.dataframe(
                    market_summary,
                    use_container_width=True,
                    hide_index=True
                )

            selected_history = pair_history[
                pair_history["Market"] == selected_history_market
            ].sort_values("Timestamp")

            history_currency = get_quote_currency(history_pair)

            # ------------------------------------------------
            # HISTORICAL MID PRICE
            # ------------------------------------------------

            st.divider()

            st.subheader("Historical Mid Price")

            fig = go.Figure()

            fig.add_trace(
                go.Scatter(
                    x=selected_history["Timestamp"],
                    y=selected_history["Mid Price"],
                    mode="lines+markers",
                    name="Mid Price"
                )
            )

            fig.update_layout(
                xaxis_title="Snapshot Time",
                yaxis_title=f"Mid Price ({history_currency})",
                height=400,
                hovermode="x unified"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            # ------------------------------------------------
            # HISTORICAL LIQUIDITY
            # ------------------------------------------------

            st.divider()

            st.subheader("Historical Liquidity")

            fig = go.Figure()

            fig.add_trace(
                go.Scatter(
                    x=selected_history["Timestamp"],
                    y=selected_history["Bid Liquidity"],
                    mode="lines+markers",
                    name="Buy Liquidity"
                )
            )

            fig.add_trace(
                go.Scatter(
                    x=selected_history["Timestamp"],
                    y=selected_history["Ask Liquidity"],
                    mode="lines+markers",
                    name="Sell Liquidity"
                )
            )

            fig.update_layout(
                xaxis_title="Snapshot Time",
                yaxis_title=f"Liquidity ({history_currency})",
                height=400,
                hovermode="x unified"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            # ------------------------------------------------
            # HISTORICAL LIQUIDITY IMBALANCE
            # ------------------------------------------------

            st.divider()

            st.subheader("Historical Liquidity Imbalance")

            fig = go.Figure()

            fig.add_trace(
                go.Scatter(
                    x=selected_history["Timestamp"],
                    y=selected_history["Imbalance %"],
                    mode="lines+markers",
                    name="Liquidity Imbalance"
                )
            )

            fig.add_hline(
                y=0,
                line_dash="dash"
            )

            fig.update_layout(
                xaxis_title="Snapshot Time",
                yaxis_title="Imbalance (%)",
                height=400,
                hovermode="x unified"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            # ------------------------------------------------
            # ORDER WALL PERSISTENCE
            # ------------------------------------------------

            st.divider()

            st.subheader("Order Wall Persistence")

            if wall_history.empty:

                st.info(
                    "No historical order wall observations available."
                )

            else:

                persistence = market_engine.analyze_wall_persistence(
                    wall_history,
                    history_pair
                )

                if not persistence.empty:

                    st.write(
                        "This analysis identifies nearby price "
                        "regions where large walls were detected "
                        "across multiple snapshots."
                    )

                    st.dataframe(
                        persistence,
                        use_container_width=True,
                        hide_index=True
                    )

                    st.caption(
                        "Repeated detection indicates recurring "
                        "large-order regions, not proof that the "
                        "same individual orders remained in place."
                    )

                else:

                    st.info(
                        "No repeated wall regions have been detected "
                        "across multiple snapshots yet."
                    )


# ============================================================
# 13. REPORTS
# ============================================================

elif page == "Reports":

    st.header("Reports")

    st.write(
        "Download market observations, order wall analysis, "
        "and historical records."
    )

    display_snapshot_information()

    # --------------------------------------------------------
    # CURRENT MARKET REPORT
    # --------------------------------------------------------

    st.divider()

    st.subheader("Current Market Report")

    if analyses:

        report_rows = []

        for market, metrics in analyses.items():

            report_rows.append({

                "Trading Pair": trading_pair,

                "Market": market,

                "Snapshot Timestamp": snapshot_time,

                "Quote Currency": quote_currency,

                "Mid Price": metrics.get("Mid Price"),

                "Best Bid": metrics.get("Best Bid"),

                "Best Ask": metrics.get("Best Ask"),

                "Spread": metrics.get("Spread"),

                "Spread %": metrics.get("Spread %"),

                "Bid Liquidity": metrics.get("Bid Liquidity"),

                "Ask Liquidity": metrics.get("Ask Liquidity"),

                "Total Liquidity": metrics.get("Total Liquidity"),

                "Imbalance %": metrics.get("Imbalance %")

            })

        current_report = pd.DataFrame(report_rows)

        current_report = prepare_report_dataframe(
            current_report
        )

        st.dataframe(
            current_report,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            label="Download Current Market Report",
            data=current_report.to_csv(
                index=False
            ).encode("utf-8"),
            file_name=(
                f"{trading_pair.replace('/', '_')}_market_report.csv"
            ),
            mime="text/csv"
        )

    else:

        st.info("No current market report is available.")

    # --------------------------------------------------------
    # ORDER WALL REPORT
    # --------------------------------------------------------

    st.divider()

    st.subheader("Order Wall Report")

    wall_report = build_wall_dataframe(wall_results)

    if not wall_report.empty:

        wall_report.insert(
            0,
            "Trading Pair",
            trading_pair
        )

        wall_report.insert(
            1,
            "Snapshot Timestamp",
            snapshot_time
        )

        wall_report["Quote Currency"] = quote_currency

        wall_report = prepare_report_dataframe(
            wall_report
        )

        st.dataframe(
            wall_report,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            label="Download Order Wall Report",
            data=wall_report.to_csv(
                index=False
            ).encode("utf-8"),
            file_name=(
                f"{trading_pair.replace('/', '_')}_order_walls.csv"
            ),
            mime="text/csv"
        )

    else:

        st.info(
            "No order walls are currently available for reporting."
        )

    # --------------------------------------------------------
    # HISTORICAL REPORTS
    # --------------------------------------------------------

    st.divider()

    st.subheader("Historical Reports")

    market_history, wall_history = (
        market_engine.load_historical_data()
    )

    if not market_history.empty:

        historical_market_report = prepare_report_dataframe(
            market_history
        )

        st.download_button(
            label="Download Historical Market Data",
            data=historical_market_report.to_csv(
                index=False
            ).encode("utf-8"),
            file_name="deep_brain_market_history.csv",
            mime="text/csv"
        )

    else:

        st.info(
            "No historical market data available yet."
        )

    if not wall_history.empty:

        historical_wall_report = prepare_report_dataframe(
            wall_history
        )

        st.download_button(
            label="Download Historical Order Wall Data",
            data=historical_wall_report.to_csv(
                index=False
            ).encode("utf-8"),
            file_name="deep_brain_wall_history.csv",
            mime="text/csv"
        )

    else:

        st.info(
            "No historical wall data available yet."
        )


# ============================================================
# 14. FOOTER
# ============================================================

st.divider()

st.caption(
    "Deep Brain Order Book Analyzer | "
    "Independent market analysis project"
)
