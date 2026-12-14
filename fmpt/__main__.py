"""Repository checks and saved FMPT reports. Training entry points are documented separately."""
import argparse
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def registered_plans():
    checked = []
    for checksum in (ROOT/'fmpt/modeling/reports').rglob('*.sha256'):
        plan = checksum.with_suffix('.md')
        if not plan.exists():
            raise FileNotFoundError(f'Registered plan missing: {plan}')
        expected = checksum.read_text(encoding='utf-8').split()[0]
        actual = hashlib.sha256(plan.read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f'Registered plan hash mismatch: {plan}')
        checked.append(str(plan.relative_to(ROOT)))
    return checked


def external_inputs(data_root):
    deliveries = [
        'extracted/darvish_v9/data/delivery/yu_darvish_fmpt_v9_final/ff_vs_st',
        'extracted/darvish_v9/data/delivery/yu_darvish_fmpt_v9_final/ff_vs_sl',
        'work/darvish_v11_st_vs_sl/data/delivery/yu_darvish_fmpt_v11_st_vs_sl',
        *[f'work/cueto_v3/data/delivery/johnny_cueto_fmpt_v3_{pair}'
          for pair in ['ff_vs_sl', 'ff_vs_si', 'sl_vs_si']],
    ]
    required = []
    for delivery in deliveries:
        base = data_root/delivery
        required.extend(base/f for f in ['pitch_table.csv', 'features/fmpt_c9_scalar.csv',
                                         'features/pitch_context_M0b_full.csv'])
        for bank in ['matrices', 'matrices_A8_pkh_fs']:
            required.append(base/'contract'/bank/'uid_order.csv')
            required.extend(base/'contract'/bank/f'X_{m}.npy' for m in ['M1','M2','M4','M5'])
    required.extend([
        data_root/'work/darvish_v11_st_vs_sl/data/raw/meta_v2/statsapi/darvish_statsapi_pitch_feed.csv',
        data_root/'work/cueto_v3/data/raw_cueto/meta/cueto_statsapi_pitch_feed.csv',
        data_root/'extracted/darvish_v9/data/delivery/yu_darvish_fmpt_v9_final/ff_vs_st/features/NOT_model_inputs.txt',
    ])
    return [str(p) for p in required if not p.is_file()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    check = sub.add_parser('check', help='Verify saved reports, registered plans and external-input availability')
    check.add_argument('--data-root', type=Path, default=Path(os.environ.get('FMPT_DATA_ROOT', str(ROOT/'data'))))
    check.add_argument('--require-data', action='store_true', help='Fail if external modeling inputs are absent')
    report = sub.add_parser('report', help='Rebuild the overview CSV and plot from saved reports; no training')
    report.add_argument('--output', type=Path, default=ROOT/'outputs/fmpt_report')
    args = parser.parse_args()
    if args.command == 'check':
        from .reporting import summary
        plans = registered_plans()
        table = summary()
        missing = external_inputs(args.data_root.expanduser().resolve())
        print(json.dumps({'saved_report_comparisons': len(table), 'registered_plans_verified': len(plans),
                          'external_data_root': str(args.data_root), 'missing_external_files': missing,
                          'saved_report_replay_ready': True, 'external_model_inputs_present': not missing}, indent=2))
        return 1 if args.require_data and missing else 0
    from .reporting import render
    table = render(args.output)
    print(table.to_string(index=False))
    print(f'Wrote saved-report overview to {args.output}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
