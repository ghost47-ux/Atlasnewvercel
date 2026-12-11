"""Apply FIX I2 — CRT distribution-rejection entry-time gate (Sep 9 loss #347).

Forensics: CRT fired LONG @4412.58 at 14:45. Bars 346 (cpos 7%) and 347
(cpos 1%) BOTH shut at the bottom extreme of their range right after a
vertical 14pt/bar run to 4426 — textbook distribution rejection at the top.
The next bar dumped 39pts through the SL. The 1H rate-flow gate (FIX I)
didn't apply because 1H closes were still green.

Refine-not-remove: when the last TWO closed 15M bars both shut at the
extreme AGAINST the CRT direction while price sits in the top/bottom 25% of
the session range (distribution wall), do NOT fill market — stage a LIMIT
at the retracement level (existing _find_retracement_limit mechanism). If
no valid retracement exists, skip with a logged defect (the 39pt dump IS
the retracement the gate waits for).
"""
import ast

P = "trading_engine/opportunity.py"
src = open(P, encoding="utf-8").read()

anchor = """                                _enh_ctx["entry_mode"] = "CRT_RATEFLOW_LIMIT"
                except Exception:
                    pass"""
assert anchor in src, "FIX I tail anchor not found"

new = """                                _enh_ctx["entry_mode"] = "CRT_RATEFLOW_LIMIT"
                except Exception:
                    pass
                # FIX I2 — CRT distribution-rejection re-check (Sep 9 #347).
                # Two consecutive 15M closes at the range extreme AGAINST the
                # trade direction, with price in the top/bottom quarter of the
                # recent 16-bar range = distribution wall. Do not fill market
                # into it: stage a retracement LIMIT (same mechanism as FIX I)
                # or skip when none exists. Refine-not-remove: the CRT
                # geometry itself stays valid; only the FILL timing changes.
                try:
                    if i >= 2:
                        _rngA = max(float(df["high"].iloc[i]) - float(df["low"].iloc[i]), 1e-9)
                        _rngB = max(float(df["high"].iloc[i-1]) - float(df["low"].iloc[i-1]), 1e-9)
                        _cposA = (float(df["close"].iloc[i]) - float(df["low"].iloc[i])) / _rngA
                        _cposB = (float(df["close"].iloc[i-1]) - float(df["low"].iloc[i-1])) / _rngB
                        _shut_against = (
                            (direction == "LONG" and _cposA <= 0.15 and _cposB <= 0.15) or
                            (direction == "SHORT" and _cposA >= 0.85 and _cposB >= 0.85))
                        if _shut_against:
                            _w0d = max(0, i - 16)
                            _hi16 = max(float(df["high"].iloc[j]) for j in range(_w0d, i + 1))
                            _lo16 = min(float(df["low"].iloc[j]) for j in range(_w0d, i + 1))
                            _band = max(_hi16 - _lo16, 1e-9)
                            _pos_in_band = (float(df["close"].iloc[i]) - _lo16) / _band
                            _at_wall = (
                                (direction == "LONG" and _pos_in_band >= 0.75) or
                                (direction == "SHORT" and _pos_in_band <= 0.25))
                            if _at_wall:
                                _i2_limit = _find_retracement_limit(df, i, direction, atr)
                                _i2_ok = False
                                if _i2_limit is not None:
                                    if direction == "LONG" and _i2_limit < entry_price:
                                        entry_price = float(_i2_limit); _i2_ok = True
                                    elif direction == "SHORT" and _i2_limit > entry_price:
                                        entry_price = float(_i2_limit); _i2_ok = True
                                if _i2_ok:
                                    _enh_ctx["entry_mode"] = "CRT_DISTRO_LIMIT"
                                else:
                                    _memory.log_defect(
                                        f"CRT distro-rejection gate: 2x extreme closes "
                                        f"against at range wall — no retracement, skip",
                                        {"bar": int(i)})
                                    return None
                except Exception:
                    pass"""
assert anchor in src
src = src.replace(anchor, new, 1)
open(P, "w", encoding="utf-8", newline="").write(src)
ast.parse(open(P, encoding="utf-8").read())
print("opportunity.py: FIX I2 applied and parsed OK")
