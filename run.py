"""Run the original NFL trajectory experiment and ball-landing ablation."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from nfl import config
from nfl.data import load_data
from nfl.eda import run_eda
from nfl.preprocessing import prepare_records
from nfl.experiments import run_single_gru, run_context_models
from nfl.evaluation import evaluate_models
from nfl.ablation import run_ablation

ROOT = Path(__file__).resolve().parent


def fresh_output_dir(path):
    """Keep earlier runs and choose the next available results folder."""
    path = Path(path).expanduser().resolve()
    candidate = path
    number = 2
    while candidate.exists() and (not candidate.is_dir() or any(candidate.iterdir())):
        candidate = path.with_name(f"{path.name}_{number:02d}")
        number += 1
    candidate.mkdir(parents=True, exist_ok=True)
    print(f"Results directory: {candidate}", flush=True)
    return candidate


def figure_writer(directory):
    directory.mkdir(parents=True, exist_ok=True)
    def save_figure(fig, filename):
        target = directory / filename
        fig.savefig(target, dpi=170, bbox_inches='tight')
        print(f'Saved: {target.resolve()}')
    return save_figure


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'nfl-big-data-bowl-2026-prediction')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'results')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--ablation-only', action='store_true', help='Train only the matched single-player GRU pair; leave archived results intact.')
    mode.add_argument('--original-only', action='store_true', help='Run only the original three models.')
    mode.add_argument('--include-ablation', action='store_true', help='Run the original experiment and ablation (default).')
    args = parser.parse_args(argv)

    output = fresh_output_dir(args.output_dir)
    include_ablation = not args.original_only and not args.ablation_only
    figures = output / 'figures'
    save_figure = figure_writer(figures)
    plt.rcParams.update({'figure.figsize': (10, 5), 'figure.dpi': 110,
                         'axes.grid': True, 'grid.alpha': 0.25,
                         'axes.spines.top': False, 'axes.spines.right': False})
    pd.set_option('display.max_columns', 35)
    pd.set_option('display.width', 130)
    print('pandas:', pd.__version__, '| NumPy:', np.__version__)
    print('Device:', config.DEVICE)
    settings = {key: getattr(config, key) for key in ['SEED','HISTORY_STEPS','BATCH_SIZE','MAX_EPOCHS',
                'PATIENCE','LR','HID_DIM','N_LAYERS','DROPOUT','TEACHER_FORCING_RATIO','K_NEIGHBORS','N_HEADS','D_LATENT',
                'TRAIN_WEEKS','VAL_WEEKS','TEST_WEEKS']}
    settings.update(mode='ablation-only' if args.ablation_only else 'original-plus-ablation' if include_ablation else 'original-only',
                    device=str(config.DEVICE), torch_version=torch.__version__, canonicalization=False,
                    game_bootstrap_repetitions=2000)
    (output / 'run_config.json').write_text(json.dumps(settings, indent=2))

    input_df, output_df, selected_weeks = load_data(args.data_dir)
    assert set(range(1, 19)).issubset(set(selected_weeks)), 'All 18 weekly pairs are required.'
    receiver_separation = None
    if not args.ablation_only:
        # The original notebook ran EDA on all 18 weeks before training.
        receiver_separation = run_eda(input_df, output_df, selected_weeks, figures, save_figure)
        plt.close('all')
    config.reset_seed()
    all_records, train_records, val_records, test_records = prepare_records(input_df, output_df)
    if args.ablation_only:
        del input_df, output_df, all_records
        ablation_dir = output / 'ablation'
        run_ablation(train_records, val_records, test_records, ablation_dir, figure_writer(ablation_dir))
        return

    gru_model, learning_df = run_single_gru(train_records, val_records, test_records, output, save_figure)
    learning_df.to_csv(output / 'gru_learning_curves.csv', index=False)
    plt.close('all')
    attention_model, transformer_model, val_loader, test_loader, attn_history, trans_history = run_context_models(
        all_records, input_df, train_records, val_records, test_records, learning_df, output, save_figure)
    attn_history.to_csv(output / 'attention_learning_curves.csv', index=False)
    trans_history.to_csv(output / 'transformer_learning_curves.csv', index=False)
    del input_df, output_df
    evaluate_models(gru_model, attention_model, transformer_model, val_loader, test_loader,
                    test_records, receiver_separation, figures, save_figure)
    plt.close('all')
    if include_ablation:
        del attention_model, transformer_model, val_loader, test_loader, all_records
        # The ablation does not use neighboring players.
        for records in (train_records, val_records, test_records):
            for record in records:
                for key in ("neighbors", "neighbor_lengths", "neighbor_ids"):
                    record.pop(key, None)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        ablation_dir = output / 'ablation'
        run_ablation(train_records, val_records, test_records, ablation_dir, figure_writer(ablation_dir), gru_model)
    print(f"Finished. Results saved in {output}", flush=True)


if __name__ == '__main__':
    main()
