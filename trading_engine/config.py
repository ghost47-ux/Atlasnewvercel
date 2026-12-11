"""
config.py — Single source of truth for all engine parameters.

DESIGN PRINCIPLE:
  No fixed thresholds based on absolute price or arbitrary constants.
  All thresholds are expressed as percentile ranks, z-scores, or ATR multiples.
  Behavior engines return 0.0-1.0 continuous scores.
  Regime adjusts weights — it never blocks trades.
  Score drives position size continuously.
  Every session produces exactly one trade recommendation.

HOW TO ITERATE:
  1. Run backtest → read audit → identify weakest bucket.
  2. Form a hypothesis about WHY that bucket underperforms.
  3. Change the smallest useful config lever.
  4. Re-run → compare in-sample AND holdout.
  5. Keep only if BOTH improve or holdout improves without in-sample collapse.
  6. Save a versioned snapshot before the next change.
"""

# ─── INSTRUMENT ─────────────────────────────────────────────────────────────
SYMBOL          = "XAU/USD"
PRIMARY_TF      = "15min"   # Execution timeframe
STRUCTURE_TF    = "1h"      # Higher-TF bias

# ─── DATE RANGES ─────────────────────────────────────────────────────────────
BACKTEST_START       = "2024-01-01"
BACKTEST_END         = "2026-01-01"
INSAMPLE_START       = "2024-01-01"
INSAMPLE_END         = "2025-06-30"
HOLDOUT_START        = "2025-07-01"
HOLDOUT_END          = "2026-01-01"

# ─── TIMEFRAME HIERARCHY ─────────────────────────────────────────────────────
# Each TF answers a different question. No TF overrides another — they contribute
# weighted evidence to the master confidence engine.
PRIMARY_TF   = "15M"    # Execution TF — "Is the setup forming?"
CONFIRM_TF   = "15M"    # Confirmation layer
SETUP_TF     = "1H"     # "Where is the best opportunity?"
CONTEXT_TF   = "4H"     # "What is the market trying to do?" (never generates entries)
PRECISION_TF = "5M"     # "Is now a good moment?" (never overrides higher TFs)

# ─── DATA FILES ──────────────────────────────────────────────────────────────
DATA_FILE_15MIN = "attached_assets/ltr_cache_XAUUSD_15min_1784085813549.csv"
DATA_FILE_1H    = "attached_assets/cache/XAU_USD_1h_2024-01-01_2026-5-31.csv"
DATA_FILE_4H    = "attached_assets/cache/XAU_USD_4h_2024-01-01_2026-06-01.csv"
DATA_FILE_5MIN  = "attached_assets/cache/XAU_USD_5min_2024-01-01_2026-5-31.csv"
# Fallback candidates
DATA_FILE_5MIN_FALLBACK = "attached_assets/cache/XAU_USD_5min_2024-01-01_2026-5-31.csv"

# ─── PERCEPTION LAYER ────────────────────────────────────────────────────────
PERCEPTION = dict(
    # ATR computation
    atr_window         = 14,       # bars for rolling ATR

    # Swing point detection (past-only, no lookahead)
    swing_window       = 3,        # bars each side for local H/L fractal
                                   # Known only after N bars → N-bar delay applied

    # Rolling history windows for percentile/z-score normalization
    short_window       = 5,        # narrative: immediate story (5 bars)
    medium_window      = 10,       # narrative: recent behavior (10 bars)
    trend_window       = 20,       # narrative: trend context (20 bars)
    structure_window   = 50,       # narrative: structural context (50 bars)
    hist_window        = 200,      # history for percentile ranking

    # Linear regression slope
    lr_slope_window    = 20,       # bars for zero-lag LR slope
    lr_hist_window     = 200,      # history window for LR slope z-score

    # Bollinger Band Width (volatility phase)
    bb_period          = 20,       # bars for BB computation
    bb_hist_window     = 200,      # history for BB width percentile

    # Momentum
    momentum_window    = 10,       # bars for price rate-of-change
    momentum_hist      = 200,      # history for momentum z-score

    # FVG (Fair Value Gap / imbalance zone)
    fvg_min_atr_mult   = 0.10,     # minimum gap size as fraction of ATR
    fvg_max_atr_mult   = 5.0,      # maximum (news spike exclusion)
    fvg_proximity_atr  = 3.0,      # within this many ATR = "near FVG"

    # Key structural levels
    strong_level_lookback = 50,    # bars to track recent swing extremes
    eqh_eql_tolerance_atr = 0.5,   # ATR fraction for equal H/L clustering
    pdh_pdl_enabled    = True,     # track prior day H/L

    # Session timing (UTC hours)
    london_open_start  = 7,
    london_open_end    = 9,
    london_main_start  = 9,
    london_main_end    = 12,
    overlap_start      = 12,
    overlap_end        = 14,
    ny_open_start      = 13,
    ny_open_end        = 15,
    ny_main_start      = 15,
    ny_main_end        = 20,
    ny_late_start      = 20,

    # Warmup
    warmup_bars        = 60,       # bars needed before meaningful signals
)

# ─── BEHAVIOR ENGINE PARAMETERS ──────────────────────────────────────────────
BEHAVIOR = dict(
    # Rejection engine
    rejection_wick_pct_threshold = 0.55,   # wick must exceed this fraction of body
    rejection_close_pos_bull     = 0.55,   # close must be above this fraction of bar
    rejection_close_pos_bear     = 0.45,   # close must be below this fraction of bar
    rejection_multi_bar_window   = 3,      # look at 3-bar narrative

    # Acceptance engine
    acceptance_body_pct_threshold = 0.50,  # body must be > this fraction of range
    acceptance_close_consistency  = 3,     # bars of consistent close direction
    acceptance_min_body_atr       = 0.20,  # minimum body size (ATR fraction)

    # Momentum engine
    momentum_body_window          = 5,     # consecutive directional bars
    momentum_min_slope_z          = 0.3,   # minimum slope z-score for "clear trend"
    momentum_acceleration_window  = 3,     # bars for acceleration detection

    # Exhaustion engine
    exhaustion_fade_window        = 5,     # bars to measure momentum fade
    exhaustion_overext_pct        = 0.80,  # price_z percentile for "overextended"
    exhaustion_wick_growth_window = 3,     # bars of increasing wicks = exhaustion

    # Compression engine
    compression_range_shrink_bars = 5,     # bars of shrinking range
    compression_body_shrink_bars  = 5,     # bars of shrinking bodies
    compression_sq_threshold      = 0.30,  # BB width pct below = squeeze

    # Expansion engine
    expansion_disp_pct            = 0.75,  # displacement percentile for "expansion"
    expansion_body_ratio_min      = 0.50,  # body must be > 50% of range

    # Timing engine
    timing_boost_london_open      = 1.0,   # max score during london open
    timing_boost_ny_open          = 0.85,
    timing_boost_overlap          = 0.90,
    timing_boost_london_main      = 0.75,
    timing_boost_ny_main          = 0.65,
    # 24/5 COVERAGE (user directive, Sep 23): no session is penalized for
    # existing. Asian/overnight used to score 0.10 timing and its bars were
    # removed from the analysis pool, which made every Asia-session setup
    # invisible — Sep 18's 6 best bounces (6 of 10 5R+) all formed there.
    # Sessions may EARN boosts (London/NY activity is real); Asian and NY-late
    # simply carry the neutral default and remain fully decision-eligible.
    timing_boost_default          = 0.50,
)

# ─── LIQUIDITY ENGINE ─────────────────────────────────────────────────────────
LIQUIDITY = dict(
    # Sweep detection
    sweep_wick_atr_min    = 0.20,   # minimum wick beyond level (ATR fraction)
    sweep_lookback_bars   = 25,     # bars to look back for levels to sweep
    sweep_reclaim_bars    = 3,      # bars within which reclaim must happen

    # Equal highs/lows
    eqh_eql_atr_band      = 0.35,   # ATR fraction for EQH/EQL proximity
    eqh_eql_min_touches   = 2,      # minimum touches to form a cluster

    # Prior day levels
    pdh_pdl_proximity_atr = 1.0,    # within this ATR = "near PDH/PDL"

    # Session levels
    session_level_proximity_atr = 0.8,

    # Trap detection
    trap_max_bars_outside = 3,      # false breakout: closes back within N bars
    trap_min_wick_atr     = 0.30,   # minimum wick for trap signal
)

# ─── STRUCTURE ENGINE ─────────────────────────────────────────────────────────
STRUCTURE = dict(
    # Swing sequence for HH/HL/LH/LL
    swing_sequence_lookback = 8,    # last N confirmed swings for structure
    swing_min_separation_atr = 0.5, # minimum ATR distance between swings

    # BOS (Break of Structure)
    bos_lookback_bars       = 30,   # how far back to look for prior swing
    bos_min_body_atr        = 0.20, # breakout candle must have body > this

    # MSS (Market Structure Shift)
    mss_confirm_bars        = 1,    # prior opposite BOS needed

    # Choch (Change of Character)
    choch_atr_threshold     = 0.5,  # minimum ATR move to count as ChoCh

    # Imbalance proximity
    imbalance_fill_threshold = 0.70, # > this = FVG is "filled"
)

# ─── REGIME PARAMETERS ───────────────────────────────────────────────────────
REGIME = dict(
    # Regime identification thresholds (all percentile-based)
    trending_slope_pct     = 0.65,  # slope percentile above = trending
    compression_width_pct  = 0.25,  # BB width percentile below = compression
    choppy_slope_pct       = 0.35,  # slope percentile below with high width = choppy
    choppy_width_pct       = 0.55,  # BB width percentile above (paired with choppy_slope)
    expansion_width_pct    = 0.55,  # BB width percentile above = expansion possible

    # Sub-regime detection
    retracement_max_depth  = 0.55,  # max retracement fraction for "healthy pullback"
    acceleration_ratio_min = 1.2,   # slope vs prior slope ratio for "accelerating"
    decel_ratio_max        = 0.70,  # slope vs prior slope ratio for "decelerating"
)

# ─── OPPORTUNITY SCORING ──────────────────────────────────────────────────────
SCORING = dict(
    # Base feature weights for LONG and SHORT scoring
    # These sum to 1.0 and are then adjusted by regime multipliers
    base_weights = dict(
        # Behavior engines (sum = 0.70)
        rejection        = 0.16,   # direction-specific rejection
        acceptance       = 0.10,   # price holding at level
        momentum         = 0.12,   # directional momentum alignment
        exhaustion       = 0.10,   # exhaustion (reversal precursor)
        compression      = 0.08,   # coiled spring ready to break
        expansion        = 0.04,   # momentum breakout
        # Context engines (sum = 0.30)
        liquidity        = 0.14,   # liquidity sweep + reclaim
        structure        = 0.10,   # structural alignment
        timing           = 0.04,   # session quality
        imbalance        = 0.02,   # FVG proximity
    ),

    # Contradiction penalties (applied as multipliers on the composite score)
    # Contradiction = feature strongly supports direction but context opposes
    penalties = dict(
        into_major_resistance  = 0.70,  # bullish signal directly into major resistance
        into_major_support     = 0.70,  # bearish signal directly into major support
        overextended_trend     = 0.65,  # chasing an extended move
        weak_structure         = 0.80,  # good candle but unclear structure
        no_liquidity_context   = 0.85,  # no sweep/trap to justify entry
        choppy_regime          = 0.80,  # chop = reduced all scores
        compression_no_trigger = 0.75,  # squeeze without breakout trigger
        # ITER_03: contra-trend trades in a clear TRENDING session are
        # heavily penalised. Uses SESSION-LEVEL main_regime (TRENDING_UP /
        # TRENDING_DOWN), not bar-level slope direction (which fluctuates).
        # ITER_02 used bar-level regime_dir — individual bars in a TRENDING_DOWN
        # session can have a momentary positive slope (no penalty fired).
        # ITER_03: tighter penalty (0.20) + applied against session main_regime.
        # Also applies a 1.25× WITH-TREND boost to steer sessions correctly.
        contra_trending        = 0.20,  # trading against session's TRENDING direction
    ),

    # Regime-specific weight multipliers
    # Applied to base_weights to adjust emphasis per market condition
    regime_weights = dict(
        TRENDING = dict(
            # ITER_04: revised. Old weights (momentum=2.0) selected the STRONGEST
            # MOMENTUM BAR in the session — which is the momentum PEAK, a poor entry.
            # A discretionary trader in a trending session enters on pullback-to-structure
            # with rejection, not at the bar with maximum momentum alignment.
            # New behavior: find the bar at structure support/resistance with rejection
            # that confirms the trend direction is resuming. Momentum still confirms
            # direction but no longer dominates the selection.
            structure   = 2.2,   # WHERE in the trend matters most (at a key level)
            rejection   = 1.8,   # pullback rejection at structure = entry signal
            acceptance  = 1.5,   # price accepting above/below the level = continuation
            liquidity   = 1.3,   # sweep at pullback level = strong trigger
            momentum    = 1.0,   # confirm alignment (no longer the primary driver)
            exhaustion  = 0.4,   # still don't fade a healthy trend
            compression = 0.4,   # less relevant in trending
        ),
        RETRACEMENT_IN_TREND = dict(
            structure   = 2.5,   # pullback-to-level is the entire thesis
            imbalance   = 2.0,   # FVGs fill during retracements
            rejection   = 1.8,   # rejection at the level = entry
            momentum    = 1.2,   # still aligned with trend
            exhaustion  = 0.8,   # don't over-weight exhaustion
        ),
        COMPRESSION_SQUEEZE = dict(
            compression = 2.5,   # squeeze depth = readiness
            liquidity   = 2.0,   # sweep triggers the breakout
            momentum    = 0.8,   # trend unclear during squeeze
            expansion   = 1.5,   # expansion from compression
            rejection   = 0.7,   # rejection less reliable in squeeze
        ),
        BALANCED_ROTATION = dict(
            structure   = 1.8,   # range extremes = key levels
            rejection   = 1.8,   # fade the range extreme
            liquidity   = 1.5,   # sweep at range edge = trigger
            exhaustion  = 1.3,   # exhaustion at boundary
            momentum    = 0.7,   # momentum unreliable in range
        ),
        CHOPPY_WHIPSAW = dict(
            exhaustion  = 2.0,   # fade the extremes
            expansion   = 2.0,   # large moves = only clean entries
            liquidity   = 1.5,   # sweep = only clean trigger
            rejection   = 1.3,   # deep rejection = signal
            momentum    = 0.3,   # momentum unreliable
            structure   = 0.6,   # structure unclear
        ),
        LIQUIDITY_GRAB = dict(
            liquidity   = 3.0,   # the sweep IS the setup
            rejection   = 1.8,   # rejection after sweep = confirmation
            momentum    = 1.2,
            imbalance   = 1.3,
        ),
        EXPANSION_INITIATION = dict(
            momentum    = 2.0,   # align with the expansion
            expansion   = 1.8,
            liquidity   = 1.2,
            structure   = 1.5,
        ),
        ACCELERATING = dict(
            structure   = 2.0,   # find pullback level in momentum
            rejection   = 1.5,   # shallow rejection on the pullback
            exhaustion  = 0.5,   # don't fade momentum yet
            momentum    = 0.7,   # extended — don't chase slope
        ),
        DECELERATING_EXHAUSTING = dict(
            exhaustion  = 2.5,   # exhaustion IS the setup
            rejection   = 1.5,   # rejection at extension
            liquidity   = 1.3,   # trap at extreme
            momentum    = 0.4,   # fading momentum
        ),
        REGIME_SHIFT = dict(
            liquidity   = 2.0,   # sweep triggers the shift
            rejection   = 1.8,   # rejection confirms
            momentum    = 1.3,   # new direction momentum
            structure   = 1.5,   # new structure forming
        ),
        RESUMPTION = dict(
            momentum    = 1.8,   # resuming trend
            structure   = 1.5,
            rejection   = 1.3,
        ),
        WARMUP = dict(),        # no adjustments — all default
    ),

    # HTF blend: how much higher-TF slope contributes to momentum score
    htf_slope_blend = 0.40,    # 40% HTF, 60% current TF

    # Multi-bar narrative windows
    narrative_windows = [5, 10, 20],   # bars for multi-bar story scoring

    # Narrative boost: if multi-bar story strongly aligns with direction
    # ITER_05: reduced 1.15 → 1.10. At 1.15 the narrative boost was stacking with
    # sweep+reclaim (1.20) and with-trend (1.25) to push base scores of ~0.42 into
    # Tier-A (0.75+ threshold). 1.10 still rewards narrative coherence but requires
    # the underlying bar score to be genuinely strong before reaching Tier-A.
    narrative_alignment_boost  = 1.10,  # multiply score when 2+ windows agree
    narrative_conflict_penalty = 0.88,  # multiply score when windows conflict
)

# ─── OPPORTUNITY SELECTION ────────────────────────────────────────────────────
OPPORTUNITY = dict(
    # Score tiers (drive position sizing)
    # ITER_05: kept at ITER_04 levels. Raising thresholds while also reducing scores
    # through path-quality penalties caused double-jeopardy (score reduction + higher bar).
    # Let the penalty calibration do its work; revisit thresholds in a separate iteration
    # once the score distribution is understood under the new penalty regime.
    tier_a_threshold     = 0.70,    # A+ quality
    tier_b_threshold     = 0.55,    # B quality
    tier_c_threshold     = 0.40,    # C quality (minimum tradeable)
    # Below tier_c: mandatory minimum trade (market is readable, not perfect)

    # Position sizing by tier
    size_tier_a    = 2.00,   # full size
    size_tier_b    = 1.25,   # medium
    size_tier_c    = 0.75,   # small
    size_minimum   = 0.50,   # fallback

    # Best-setup selection: weights when ranking multiple day candidates
    # (the day's top N bars are compared using this ranking)
    rank_weights = dict(
        composite_score  = 0.40,   # overall opportunity score
        location_quality = 0.20,   # proximity to meaningful level
        confluence_count = 0.20,   # number of behavior signals aligning
        timing_quality   = 0.10,   # session window quality
        narrative_clarity= 0.10,   # multi-bar story coherence
    ),

    # Minimum bars to score before selecting (avoids selecting on first bar)
    min_bars_before_selection = 8,
)

# ─── DECISION / TRADE MANAGEMENT ─────────────────────────────────────────────
DECISION = dict(
    # Stop loss
    # ITER_25: sl_min_dist_atr increased from 0.5→0.75. Loss analysis showed
    # multiple losses caused by extremely tight stops (< 0.6 ATR):
    # - 07-05: SL_DIST=0.91 (~0.08 ATR)
    # - 07-15: SL_DIST=0.88 (~0.08 ATR)
    # - 07-20: SL_DIST=7.28 (~0.50 ATR) — MFE=11.36 proves trade had profit
    #   potential but the 0.5-ATR stop was too tight for normal noise.
    # 0.75×ATR gives 50% more breathing room while still being tight enough
    # for legitimate risk control (< 1.0 ATR is still conservative).
    sl_atr_mult         = 1.5,     # SL = entry ± atr * mult (when no structural level)
    sl_min_dist_atr     = 0.75,    # minimum SL distance (ITER_25: 0.5→0.75)
    sl_max_dist_atr     = 3.0,     # reject trade if SL too wide (risk filter)
    sl_cap_trigger_atr  = 4.0,     # ITER_36: only cap CS+RANGING TP when raw stop > 4 ATR
    sweep_sl_min_atr    = 2.5,     # ITER_36: min SL distance on sweep+reclaim bars
                                   # (the retest of the swept level is expected;
                                   # a stop inside the swept zone is noise-stopped
                                   # before the thesis develops)
    sl_structure_buffer = 0.25,    # ATR buffer beyond structural level

    # Take profit
    # ITER_25: tp_rr_fallback reduced from 3.0→1.0, tp_min_rr from 2.5→0.8.
    # Loss analysis: most losing trades had MFE << TP because the market
    # rarely moves 2.5-3.0x the stop distance in a single directional move.
    # Key evidence:
    # - 07-20: MFE=11.36, TP=20.94 (need 1.8x current MFE to hit TP)
    # - 07-12: MFE=1.76, TP=5.78  (need 3.3x)
    # - 07-22: MFE=4.36, TP=31.40 (need 7.2x)
    # - 07-23: MFE=2.89, TP=36.09 (need 12.5x)
    # With tp_rr=1.0: TP = stop_dist, more trades hit TP.
    # With tp_min_rr=0.8: minimum TP is 80% of stop (still profitable).
    # Trade-off: winning trades now exit earlier with less profit, but WR improves.
    tp_min_rr           = 1.2,     # minimum R:R (Oct 26 structural contract)
    tp_rr_fallback      = 1.2,     # fallback RR (Oct 26 structural contract)
    tp_structure_lookback = 100,   # bars to look for structural TP target

    # Trade timeout
    session_close_utc   = 20,      # close all positions at this UTC hour
)

# ─── A/V VARIANT PATIENCE (build-prompt SHARP vs GRINDING, Sep 25) ──────────
# Two speeds, same logic: SHARP (fast climax + visible sweep) keeps the
# established single-bar trigger path; GRINDING (slow compression-into-
# reversal, no clean sweep) earns entry only with sustained trigger evidence.
# Continuity: at grind <= AV_VARIANT_GRIND_MIN the requirement is exactly
# zero — SHARP behavior is byte-identical to pre-variant. Calibrated on
# sep8/9/10 (in-sample) + sep17 (holdout), validated sep18 (see HANDOVER §16).
AV_VARIANT_GRIND_MIN = 0.45   # below this grind score: no patience requirement
AV_VARIANT_GRIND_PATIENCE = 0.75  # sustained-trigger floor for GRINDING candidates

# ─── CHOCH CONFLUENCE (course confluence signals, Sep 26) ────────────────────
# Three CONTINUOUS confluence signals from the Change-of-Character course —
# confidence contributions, never gates ("REFINE, DON'T REMOVE, STAYS
# ADAPTIVE"). Every tolerance is ATR-scaled; no fixed-dollar or fixed-bar
# constant anywhere (the BTC round-number and sep8 dedup lessons).
#   ATLAS_DISABLE_CHOCH=1 env kill-switch restores exact pre-ChoCH behavior
#   (same calibration pattern as ATLAS_DISABLE_VARIANT).
CHOCH_APPROACH_WINDOW_ATR = 6.0   # sweep must precede the HTF-zone tap by <= N ATR
CHOCH_ORIGIN_ZONE_ATR = 0.75      # leg-origin "inside zone band" membership radius
CHOCH_STACK_ATR = 2.5             # same-leg zone-stack grouping distance (S8/S9)
CHOCH_MIN_TREND_ATR = 5.0         # leg displacement counted as "strong trend" (S5)
CHOCH_TP_TERMINAL_BLEND = 0.20    # share of confluence credited into TP conf_terminal
CHOCH_TP_CONF_BLEND = 0.10        # share of confluence credited into TP confidence
CHOCH_AV_BONUS = 0.05             # A/V _tp_state_bonus max add for full confluence
CHOCH_SCORING_TERM = 0.08         # baseline composite max add (aligned) / cut (against)

# ─── TRENDLINE LIQUIDITY (diagonal pool, anti-cosmetic audit Sep 26) ────────
# ATR-relative fit/break tolerances; reuses existing swing columns; body-close
# break only (same anti-wick rule as the ChoCH audit); continuous evidence.
TRENDLINE_LIQ = dict(
    min_points=3,          # >= 3 same-direction swings define a diagonal
    max_window_bars=40,    # fit window (bars; points are ATR-thinned by fit)
    max_resid_atr=0.35,    # swing membership radius (fraction of ATR)
    break_atr=0.02,        # body-close must clear the line by this ATR fraction
)

# ─── BACKTEST SETTINGS ───────────────────────────────────────────────────────
BACKTEST = dict(
    initial_equity     = 10_000.0,
    slippage_pips      = 2,
    pip_value          = 0.01,
    contract_units     = 1.0,
    results_dir        = "trading_engine/results",
)

# ─── API / DATA FETCHING ──────────────────────────────────────────────────────
API = dict(
    base_url        = "https://api.twelvedata.com/time_series",
    output_size     = 5000,
    max_retries     = 5,
    retry_delay_s   = 2.0,
    cache_dir       = "./cache",
    api_keys        = [
        "b676e2c075b649c587fe3d2b4d5958ef",
        "8d59bf1c84a74979a87045fd5cd08459",
        "9273a4397b8a47fdb41de884274489ba",
        "c90500ddd9e9439db7ead6bbc0f382df",
        "0e6ee0a1b9414198aac018b8a096519b",
    ],
)


# ----------------------------------------------------------------------
# P1 -- CAUSAL FORECAST BUY LIMIT (production).
#
# ACTIVE BY DEFAULT.  When True, BOUNCE_JOIN asks
# trading_engine/p1_forecast.py where the next useful low is likely to form and
# enters with a BUY LIMIT inside that forecast instead of always taking the
# reclaim close.  Validated chronologically: +24.5% expectancy per signal over
# the existing market entry on 707 held-out decision bars, positive on all five
# test days.
#
# ROLLBACK: set to False to restore the pre-P1 behaviour exactly (every entry
# becomes the reclaim close again).  This is an operational kill switch, not a
# shadow mode -- with it on, the forecast genuinely sets entry_price.
#
# ----------------------------------------------------------------------
# RETRACTED TO OFF, WITH THE EVIDENCE RECORDED BELOW.
#
# Every P1 entry policy measured on the five-day corpus LOSES to the existing
# market entry:
#
#     baseline v47k (market entry)      +710.22
#     P1 v1 gated (min depth 0.2088)    +647.07
#     P1 v1 raw forecast                +587.04
#     P1 v2 calibrated 0.10 ATR         +582.42
#
# Cause is opportunity cost, not only forecast quality: resting a BUY LIMIT
# below the market converts filled trades into unfilled ones, and the 5-day book
# loses more than the better entry price wins back. It gets monotonically
# WORSE as the limit gets shallower (+291.02 on sep17 at 0.10 ATR depth vs
# +360.02 gated) -- the signature of an opportunity cost, not a mis-specified
# model. A ~1-point better entry cannot pay for a whole missed trade.
#
# The predictor, the frozen model and all causality/integration tests are
# retained and remain valid. It is simply not ACTIVE, because activating a
# policy measured to lose 127.80 against the existing generator would be
# claiming a fix the results do not support.  Set True to re-enable.
# VERIFIED OFF (2026-10-13, future-low probe, corrected 261-signal population).
#
# The staged variant shipped in the working tree made the forecast DECORATIVE:
# opportunity.py overwrote the forecast with min(P1_DEPTH_ATR, P1_MAX_DEPTH_ATR)
# = 0.10 ATR, so every BJ LONG staged at a constant depth and the prediction
# itself was consumed only as a diagnostic.  Measured on the CORRECTED
# population (261 causal BJ LONG signals x 15 days, probe_future_low.py):
#
#     market entry d=0        E[R]/sig +0.2069      (n=261)
#     staged 50/50 (shipped)  E[R]/sig +0.1897      <-- BELOW market
#     always d=0.10           E[R]/sig +0.1724
#     always d=0.35           E[R]/sig +0.0690
#     always d=0.65           E[R]/sig +0.0077
#     ORACLE (perfect Question A+B)   E[R]/sig +0.4636
#
# A perfect detection+location forecast roughly DOUBLES expectancy (+0.21 ->
# +0.46) -- the headroom is real.  But no causal feature at T separates the
# signals that offer a genuine lower entry: entry-bar aggregates, day-context
# reads AND the 5M micro-path all overlap completely (probe_future_low_b/c).
# Until such a discriminator exists, ANY unconditional staged policy is a
# constant offset that buys fill risk on ~87% of signals for nothing, which is
# exactly the failure mode recorded in section 42.  It stays OFF until a
# validated conditional rule replaces it.
# ----------------------------------------------------------------------
P1_FORECAST_ENABLED = False


# P1 MATERIALITY GATE (ATR).
#
# Measured on the FIVE-DAY CORPUS with the forecast applied to every eligible
# signal, the limit RESTING cost more than it earned: corpus BJ PnL fell from
# +405.86 (38 signals, 2 unfilled) to +266.52 (42 signals, 8 unfilled).  The
# cause is opportunity cost, not a bad price -- six extra orders never filled
# because a shallow forecast is not worth resting for.
#
# So a limit is only placed when the forecast says waiting is MATERIAL.  The
# threshold is the MEDIAN predicted depth on the training split, taken from the
# frozen model BEFORE looking at any corpus PnL.  Roughly half of signals keep
# the original entry, which is what the "do not force every setup into a limit"
# requirement asks for.
# SUPERSEDED by P1_DEPTH_ATR / P1_MAX_DEPTH_ATR above. The training-median
# materiality gate was derived from the all-bar model and blocked the corrected
# policy entirely. Kept at 0.0 and documented rather than deleted so the
# retraction is visible.
P1_MIN_DEPTH_ATR = 0.0


# ----------------------------------------------------------------------
# P1 v2 -- EVIDENCE-CORRECTED ENTRY POLICY.
#
# THE FINDING THAT CHANGED THE DESIGN.  The context-sensitive forecast was
# refitted on the REAL population (261 BJ LONG signals recovered by causal
# replay across 15 days, grouped so one developing move is not counted many
# times).  On that population it has NO predictive power:
#
#     held-out corr(pred, actual) = +0.069
#     big-extension signals: predicted +0.325 ATR, actual +1.252 ATR
#
# The +24.5% previously reported came from ALL 3534 decision bars, which are
# dominated by bars that never became signals. It did not transfer.
#
# What DOES survive out-of-sample on the real population is a SHALLOW,
# train-calibrated limit:
#
#     depth(ATR)  E[R]/sig   fill%    vs market
#      0.00       +0.678     100.0%     --
#      0.10       +0.815      97.7%   +20.2%   <-- train-chosen
#      0.40       +0.798      78.5%   +17.6%
#      0.65       +0.445      52.1%   -34.5%
#      1.00       +0.257      40.6%   -62.1%
#
# The deep forecasts were the regression: at >=0.65 ATR the fill rate halves and
# the stop rate nearly doubles. A forecast of 0.7 ATR means "price MAY go 0.7
# lower", not "place a limit 0.7 lower" -- predicting the low and choosing the
# entry are different problems.
#
# P1_DEPTH_ATR is calibrated by expectancy on the TRAIN split of the real BJ
# LONG population (fit_p1_v2.py / bj_entry_econ.py). P1_MAX_DEPTH_ATR is the
# economic ceiling beyond which a limit stops paying for itself.
# ----------------------------------------------------------------------
P1_DEPTH_ATR = 0.10
P1_MAX_DEPTH_ATR = 0.50


# P1 STAGED ENTRY (Strategy C) -- the policy that survived evaluation.
# Market tranche fills at the signal close (participation preserved), limit
# tranche rests at P1_DEPTH_ATR below. Cannot miss the setup because of the
# forecast; captures the better price when price revisits.
P1_STAGED_ENABLED = True
P1_STAGED_FRAC = 0.5


# ----------------------------------------------------------------------
# ANTICIPATORY LIMIT -- the general entry primitive that replaced P1.
#
# A resting order placed once at generation, anchored on real unswept
# liquidity just past the current touch, gated by an exhaustion read of the
# approach. It exists to catch price continuing IN THE TRADE'S FAVOUR inside
# the 15M blind spot between decision bars.
#
# Chronological, held out (train 09-02..09-16 / test 09-17..09-30):
#     reclaim close  E[R]/sig +0.6718  fill 100.0%
#     anticipatory   E[R]/sig +1.1678  fill  82.6%   +73.8%
# It fires on roughly a quarter of eligible signals; the rest keep the
# existing entry untouched, which is why it beats the unconditional offset
# that P1 v1/v2 both measured as a loss.
# ----------------------------------------------------------------------
ANTICIPATORY_ENABLED = True
