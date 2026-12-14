"""Run the single-player GRU ball-landing ablation on its own."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

from nfl.config import TRAIN_WEEKS, VAL_WEEKS, TEST_WEEKS, DEVICE
from nfl.data import resolve_data_dir
from nfl.preprocessing import make_gru_records
from nfl.ablation import run_ablation
from run import figure_writer, fresh_output_dir

ROOT = Path(__file__).resolve().parent


def load_records(data_dir):
    root = resolve_data_dir(data_dir)
    train_dir = root / 'train' if (root / 'train').is_dir() else root
    records = []
    # Read one week at a time to avoid holding the full tracking table in RAM.
    # The notebook sorts by week and player keys, so record order is unchanged.
    for week in range(1, 19):
        x = pd.read_csv(train_dir / f'input_2023_w{week:02d}.csv', low_memory=False)
        y = pd.read_csv(train_dir / f'output_2023_w{week:02d}.csv', low_memory=False)
        x['week'], y['week'] = week, week
        x['player_to_predict'] = x['player_to_predict'].astype(str).str.strip().str.lower().isin(['true', '1', 'yes'])
        keys = ['week', 'game_id', 'play_id', 'nfl_id', 'frame_id']
        if x.duplicated(keys).any() or y.duplicated(keys).any():
            raise ValueError(f'Duplicate tracking keys in week {week}')
        print(f'Week {week:02d}: {len(x):,} input rows, {len(y):,} future rows')
        records.extend(make_gru_records(x, y))
    splits = tuple([r for r in records if r['week'] in weeks]
                   for weeks in (TRAIN_WEEKS, VAL_WEEKS, TEST_WEEKS))
    games = [{r['game_id'] for r in split} for split in splits]
    assert all(splits) and not (games[0]&games[1] or games[0]&games[2] or games[1]&games[2])
    print('Trajectories (train, validation, test):', [len(s) for s in splits])
    return splits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'nfl-big-data-bowl-2026-prediction')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'ablation_results')
    parser.add_argument('--baseline-checkpoint', type=Path,
                        help='Original notebook nfl_single_player_gru_best.pt; skips retraining the with-ball GRU.')
    args = parser.parse_args()
    output = fresh_output_dir(args.output_dir)
    checkpoint = args.baseline_checkpoint
    if checkpoint is not None and not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    # Reuse a notebook checkpoint if it is already beside the runner.
    if checkpoint is None and (ROOT / 'nfl_single_player_gru_best.pt').is_file():
        checkpoint = ROOT / 'nfl_single_player_gru_best.pt'
    print('Device:', DEVICE)
    print('Baseline:', checkpoint or 'train matched with-ball GRU')
    plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.grid': True, 'grid.alpha': .2})
    run_ablation(*load_records(args.data_dir), output, figure_writer(output),
                 baseline_checkpoint=checkpoint)


if __name__ == '__main__':
    main()
