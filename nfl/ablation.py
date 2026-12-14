"""Single-player GRU comparison with and without the ball destination."""
import json
from pathlib import Path

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from .config import PLAYER_KEYS, FRAME_KEYS, FPS, DEVICE, BATCH_SIZE, reset_seed, SEED, MAX_EPOCHS, PATIENCE, TEACHER_FORCING_RATIO
from .dataset import make_loaders, NFLPlayerDataset, collate_trajectories
from .experiments import initialize_gru
from .training import fit_gru
from .evaluation import score_models, score_summary, paired_game_bootstrap


def without_ball(records):
    # Keep the feature shape and every other input unchanged.
    result = []
    for record in records:
        static = record['static'].copy()
        static[:2] = 0.0
        result.append({**record, 'static': static})
    return result


def fit_variant(records, output_dir, save_figure, name):
    # Repeat the original seed and sample-batch initialization sequence.
    reset_seed()
    train_loader, val_loader, test_loader, sample_batch = make_loaders(*records)
    model = initialize_gru(sample_batch)
    history = fit_gru(model, train_loader, val_loader,
                      output_dir / f'{name}_best.pt', save_figure,
                      figure_name=f'{name}_learning_curves.png')
    history.to_csv(output_dir / f'{name}_learning_curves.csv', index=False)
    return model, val_loader, test_loader


def run_ablation(train_records, val_records, test_records, output_dir, save_figure,
                 baseline_model=None, baseline_checkpoint=None):
    output_dir.mkdir(parents=True, exist_ok=True)
    original = (train_records, val_records, test_records)
    masked = tuple(without_ball(records) for records in original)

    if baseline_model is not None and baseline_checkpoint is not None:
        raise ValueError('Choose either a fitted baseline or a checkpoint.')
    source = 'with-ball checkpoint from this run' if baseline_model is not None else 'retrained with original settings'
    if baseline_checkpoint is not None:
        reset_seed()
        _, _, _, sample_batch = make_loaders(*original)
        baseline_model = initialize_gru(sample_batch)
        baseline_model.load_state_dict(torch.load(baseline_checkpoint, map_location=DEVICE, weights_only=True), strict=True)
        source = str(Path(baseline_checkpoint).resolve())
        print('Using existing with-ball checkpoint:', source)
    if baseline_model is None:
        baseline_model, val_loader, test_loader = fit_variant(original, output_dir, save_figure, 'gru_with_ball')
    else:
        # The primary GRU has already been trained; use its selected checkpoint.
        from torch.utils.data import DataLoader
        val_loader, test_loader = [DataLoader(NFLPlayerDataset(r), batch_size=BATCH_SIZE,
                                  shuffle=False, collate_fn=collate_trajectories)
                                  for r in (val_records, test_records)]
    no_ball, masked_val, masked_test = fit_variant(masked, output_dir, save_figure, 'gru_without_ball')

    # Score only after both validation-selected models are ready.
    rows, contrasts, roles, horizons = [], [], [], []
    for split, left, right in [('Validation', val_loader, masked_val), ('Test', test_loader, masked_test)]:
        full = score_models(baseline_model, left)
        reduced = score_models(no_ball, right)
        assert full[FRAME_KEYS].equals(reduced[FRAME_KEYS])
        assert np.array_equal(full[['actual_x','actual_y']].to_numpy(), reduced[['actual_x','actual_y']].to_numpy())
        full['no_ball_x'] = reduced['gru_x'].to_numpy()
        full['no_ball_y'] = reduced['gru_y'].to_numpy()
        rows.extend([{'Split': split, 'Model': name, **score_summary(full, prefix)}
                     for name, prefix in [('GRU with ball landing','gru'), ('GRU without ball landing','no_ball')]])
        contrasts.append({'Split': split, 'Comparison': 'Without ball minus with ball',
                          **paired_game_bootstrap(full, 'no_ball', 'gru')})
        if split == 'Test':
            for role, group in full.groupby('role'):
                for name, prefix in [('With ball landing','gru'), ('Without ball landing','no_ball')]:
                    roles.append({'Role': role, 'Model': name, **score_summary(group, prefix)})
            for step, group in full.groupby('frame_id'):
                for name, prefix in [('With ball landing','gru'), ('Without ball landing','no_ball')]:
                    horizons.append({'Frame': step, 'Seconds': step/FPS, 'Model': name, **score_summary(group, prefix)})
    metrics = pd.DataFrame(rows)
    bootstrap = pd.DataFrame(contrasts)
    metrics.to_csv(output_dir / 'ball_landing_ablation.csv', index=False)
    bootstrap.to_csv(output_dir / 'ball_landing_bootstrap.csv', index=False)
    print(metrics.round(4).to_string(index=False))
    print(bootstrap.round(4).to_string(index=False))

    role_df, horizon_df = pd.DataFrame(roles), pd.DataFrame(horizons)
    role_df.to_csv(output_dir / 'ball_landing_role.csv', index=False)
    horizon_df.to_csv(output_dir / 'ball_landing_horizon.csv', index=False)
    (output_dir / 'ablation_config.json').write_text(json.dumps({
        'baseline_source': source, 'seed': SEED, 'max_epochs': MAX_EPOCHS,
        'patience': PATIENCE, 'batch_size': BATCH_SIZE,
        'teacher_forcing_training': TEACHER_FORCING_RATIO,
        'teacher_forcing_evaluation': 0.0, 'bootstrap_repetitions': 2000,
        'removed_features': ['ball_dx', 'ball_dy'], 'mask_value': 0.0,
        'device': str(DEVICE), 'torch_version': str(torch.__version__)
    }, indent=2))

    def export(fig, name):
        fig.savefig(output_dir / f'{name}.png', dpi=250, bbox_inches='tight')
        fig.savefig(output_dir / f'{name}.svg', bbox_inches='tight')
        plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, metric in zip(axes, ['RMSE', 'ADE', 'FDE']):
        table = metrics.pivot(index='Split', columns='Model', values=metric).reindex(['Validation', 'Test'])
        table.plot.bar(ax=ax, rot=0, legend=False)
        ax.set(xlabel='', ylabel=f'{metric} (yards)', title=metric)
        ax.set_axisbelow(True)
        ax.grid(axis='y', alpha=.2)
        for container in ax.containers:
            ax.bar_label(container, fmt='%.3f', fontsize=8, padding=2)
        ax.margins(y=.18)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.5,.90), ncol=2, frameon=False)
    fig.suptitle('Single-player GRU: ball-landing ablation', y=.98)
    fig.tight_layout(rect=[0,0,1,.77])
    export(fig, 'ball_landing_ablation')

    fig, ax = plt.subplots(figsize=(8, 3.7))
    y = np.arange(len(bootstrap))
    for i, row in bootstrap.iterrows():
        ax.plot([row['CI lower'], row['CI upper']], [i, i], marker='|', linewidth=2)
        ax.scatter(row['Delta RMSE'], i, zorder=3)
    ax.axvline(0, color='gray', linestyle='--')
    ax.set(yticks=y, yticklabels=bootstrap.Split,
           xlabel='RMSE without ball minus RMSE with ball (yards)',
           title='Paired game bootstrap: 95% confidence intervals')
    ax.invert_yaxis()
    fig.tight_layout()
    export(fig, 'ball_landing_bootstrap')

    fig, ax = plt.subplots(figsize=(8, 4.5))
    # Match the original horizon plot's minimum support rule.
    supported = horizon_df[horizon_df.Frames >= 100]
    if supported.empty:
        supported = horizon_df
    for name, group in supported.groupby('Model', sort=False):
        ax.plot(group.Seconds, group.RMSE, label=name, linewidth=2)
    ax.set(xlabel='Seconds after throw', ylabel='Coordinate RMSE (yards)', title='Held-out error by forecast horizon')
    ax.legend(frameon=False)
    fig.tight_layout()
    export(fig, 'ball_landing_horizon')

    fig, ax = plt.subplots(figsize=(8, 4.5))
    role_df.pivot(index='Role', columns='Model', values='RMSE').plot.bar(ax=ax, rot=0)
    ax.set(xlabel='Player role', ylabel='Coordinate RMSE (yards)', title='Held-out error by player role')
    ax.legend(title=None, frameon=False)
    fig.tight_layout()
    export(fig, 'ball_landing_role')
    return metrics, bootstrap
