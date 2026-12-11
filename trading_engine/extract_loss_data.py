import json

data = [json.loads(l) for l in open('trading_engine/results/micro_backtest_2024-07-01_to_2025-03-31.jsonl', encoding='utf-8')]

loss_dates = [
    '2024-07-05', '2024-07-09', '2024-07-12', '2024-07-17',
    '2024-07-19', '2024-07-20', '2024-07-22', '2024-07-23'
]

for d in data:
    if d['trade_date'] not in loss_dates:
        continue
    s = d['simulation']
    detail = d.get('detail', d.get('scorer_snapshot_top', [{}])[0].get('detail', {}))
    
    # Find the selected bar's detail from snapshot
    sel_detail = None
    if d.get('scorer_snapshot_top'):
        for c in d['scorer_snapshot_top']:
            if c['bar_idx'] == d.get('selected_bar'):
                sel_detail = c.get('detail', {})
                break
        if not sel_detail and d['scorer_snapshot_top']:
            sel_detail = d['scorer_snapshot_top'][0].get('detail', {})
    
    print(f"{'='*80}")
    print(f"DATE: {d['trade_date']} | DIRECTION: {d['direction']} | OUTCOME: {s.get('outcome','?')}")
    print(f"EXEC_TYPE: {s.get('exec_type','?'):6s} | PnL: {s.get('pnl',0):7.2f}")
    print(f"ENTRY: {d.get('entry_price',0):.2f} | SL: {d.get('stop_loss',0):.2f} | TP: {d.get('take_profit',0):.2f}")
    print(f"COMPOSITE: {d.get('composite',0):.3f} | SETUP_TIER: {d.get('setup_tier','?')}")
    print(f"SUB_CLF: {d.get('sub_classifier','?')} | HTF: {d.get('scorer_htf',0):.3f}")
    print(f"STRUCT_LABEL: {d.get('struct_label','?')}")
    print(f"REJECTION_LABEL: {d.get('rejection_label','?')}")
    print(f"ACC_LONG: {sel_detail.get('acceptance_long',0):.3f}" if sel_detail else "")
    print(f"ACC_SHORT: {sel_detail.get('acceptance_short',0):.3f}" if sel_detail else "")
    print(f"MOM_LONG: {sel_detail.get('momentum_long',0):.3f}" if sel_detail else "")
    print(f"MOM_SHORT: {sel_detail.get('momentum_short',0):.3f}" if sel_detail else "")
    print(f"EXH_LONG: {sel_detail.get('exhaustion_long',0):.3f}" if sel_detail else "")
    print(f"EXH_SHORT: {sel_detail.get('exhaustion_short',0):.3f}" if sel_detail else "")
    print(f"COMP_LONG: {sel_detail.get('compression_long',0):.3f}" if sel_detail else "")
    print(f"COMP_SHORT: {sel_detail.get('compression_short',0):.3f}" if sel_detail else "")
    print(f"EXP_LONG: {sel_detail.get('expansion_long',0):.3f}" if sel_detail else "")
    print(f"EXP_SHORT: {sel_detail.get('expansion_short',0):.3f}" if sel_detail else "")
    print(f"LIQ_LONG: {sel_detail.get('liquidity_long',0):.3f}" if sel_detail else "")
    print(f"LIQ_SHORT: {sel_detail.get('liquidity_short',0):.3f}" if sel_detail else "")
    print(f"STRUCT_LONG: {sel_detail.get('structure_long',0):.3f}" if sel_detail else "")
    print(f"STRUCT_SHORT: {sel_detail.get('structure_short',0):.3f}" if sel_detail else "")
    print(f"TIMING: {sel_detail.get('timing',0):.3f}" if sel_detail else "")
    print(f"IMB_LONG: {sel_detail.get('imbalance_long',0):.3f}" if sel_detail else "")
    print(f"IMB_SHORT: {sel_detail.get('imbalance_short',0):.3f}" if sel_detail else "")
    print(f"HTF_SLOPE: {sel_detail.get('htf_slope',0):.3f}" if sel_detail else "")
    print(f"NARRATIVE_MULT: {sel_detail.get('narrative_mult',0):.3f}" if sel_detail else "")
    print(f"REJ_LABEL: {sel_detail.get('rejection_label','?')}" if sel_detail else "")
    print(f"STRUCT_LABEL: {sel_detail.get('struct_label','?')}" if sel_detail else "")
    print(f"SWEEP_TYPE: {sel_detail.get('sweep_type','?')}" if sel_detail else "")
    print(f"SWEEP_RECLAIM: {sel_detail.get('sweep_reclaim',False)}" if sel_detail else "")
    print()
    print("  SIMULATION:")
    print(f"    MFE={s.get('mfe',0):.2f} MAE={s.get('mae',0):.2f}")
    print(f"    TIMING={s.get('timing',False)}")
    print(f"    EXEC_PRICE={s.get('exec_price','?' )}  EXEC_BAR={s.get('exec_bar','?')}")
    print()