"""Read the six locked FMPT comparisons without loading data or fitting models."""
from pathlib import Path

MODEL_ROOT = Path(__file__).resolve().parent / 'modeling'
REPORTS = MODEL_ROOT / 'reports'
COMPARISONS = {
    'darvish_ff_st': 'Darvish FF vs ST',
    'darvish_ff_sl': 'Darvish FF vs SL',
    'darvish_st_sl': 'Darvish ST vs SL',
    'cueto_ff_sl': 'Cueto FF vs SL',
    'cueto_ff_si': 'Cueto FF vs SI',
    'cueto_sl_si': 'Cueto SL vs SI',
}


def ladder(comparison):
    import pandas as pd
    darvish = REPORTS / 'darvish_v9'
    if comparison == 'darvish_ff_st':
        data = pd.read_csv(darvish / 'game_norm/test/test_ladder.csv')
        data = data[data.comp == 'ff_st'].set_index('rung')
    elif comparison == 'darvish_ff_sl':
        data = pd.read_csv(darvish / 'ff_sl_resplit/test/test_ladder.csv')
        data = data[data.arm == 'normalised'].set_index('rung')
    else:
        data = pd.read_csv(REPORTS / 'multi_v3' / comparison / 'core/test/ladder_norm.csv')
        data = data.set_index('model')
    if not data.index.is_unique:
        raise ValueError(f'Duplicate model rows: {comparison}')
    if not {'B1', 'P2', 'P3', 'P4'} <= set(data.index):
        raise ValueError(f'Incomplete ladder: {comparison}')
    return data


def summary():
    import pandas as pd
    rows = []
    for comparison, label in COMPARISONS.items():
        table = ladder(comparison)
        context, pose = table.loc['B1'], table.loc['P4']
        if context['n'] != pose['n']:
            raise ValueError(f'Unmatched evaluation sample: {comparison}')
        rows.append({
            'comparison': comparison, 'label': label, 'n_test': int(pose['n']),
            'context_auc': context['auc'], 'two_pose_auc': table.loc['P2', 'auc'],
            'trajectory_auc': table.loc['P3', 'auc'], 'pose_timing_auc': pose['auc'],
            'pose_timing_auc_lo': pose['auc_lo'], 'pose_timing_auc_hi': pose['auc_hi'],
            'pose_minus_context': pose['auc'] - context['auc'],
        })
    return pd.DataFrame(rows)


def render(output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    table = summary()
    table.to_csv(output / 'fmpt_summary.csv', index=False)
    x = np.arange(len(table))
    fig, ax = plt.subplots(figsize=(11, 5.5), layout='constrained')
    ax.bar(x - .19, table.context_auc, width=.36, color='#9aa1ac', label='Pre-pitch context (B1)')
    y = table.pose_timing_auc.to_numpy()
    intervals = np.vstack([y-table.pose_timing_auc_lo, table.pose_timing_auc_hi-y])
    ax.bar(x + .19, y, width=.36, color='#2b6cb0', yerr=intervals.clip(0),
           capsize=3, label='Pose trajectory + timing (P4)')
    ax.axhline(.5, color='#666', linestyle='--', linewidth=1)
    for xx, yy in zip(x + .19, y):
        ax.text(xx, yy-.045, f'{yy:.2f}', ha='center', color='white', fontsize=10)
    ax.set_xticks(x, [label.replace(' ', '\n', 1) for label in table.label])
    ax.set_ylim(.3, 1.03)
    ax.set_ylabel('Held-out-game test ROC-AUC')
    ax.set_title('FMPT: six within-pitcher pitch-type comparisons')
    ax.legend(loc='upper center', ncols=2, frameon=False)
    ax.spines[['top', 'right']].set_visible(False)
    fig.savefig(output / 'fmpt_overview.png', dpi=180, facecolor='white')
    plt.close(fig)
    return table
