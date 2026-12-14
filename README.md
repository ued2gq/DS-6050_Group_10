# NFL Big Data Bowl 2026: Player Trajectory Forecasting

This project investigates how recurrent and attention-based neural networks predict NFL player movement after a pass is thrown. Using the NFL Big Data Bowl 2026 Prediction dataset, the study compares three forecasting architectures against a constant-velocity baseline and examines the contribution of ball-landing information through a feature ablation experiment.

The implementation follows the original notebook (`Original_Notebook.ipynb`) and organizes the data processing, model components, training, evaluation, and visualization into reusable Python modules.

## Research objectives

- Determine whether incorporating neighboring-player information improves trajectory predictions compared with a single-player GRU.
- Evaluate whether a Transformer improves multi-step forecasting accuracy relative to recurrent models.
- Examine the contribution of ball-landing coordinates to single-player trajectory prediction.
- Assess performance across player roles, forecast horizons, and receiver–defender separation distances.

## Dataset and preprocessing

The project uses the [NFL Big Data Bowl 2026 — Prediction dataset](https://www.kaggle.com/competitions/nfl-big-data-bowl-2026-prediction/data), covering all 18 regular-season weeks of the 2023 NFL season. Tracking observations are recorded at 10 frames per second.

Weekly input files contain pre-pass player tracking and contextual information. Weekly output files contain the future player positions used as supervised targets. Records are matched using week, game, play, player, and frame identifiers.

Each trajectory uses up to 30 observed frames. Historical positions are expressed relative to the player's final observed position, and the model predicts future displacement from that position. Historical features include speed, acceleration, direction, orientation, and observed velocity. Static features describe the relative ball-landing location, prediction horizon, and player role. Variable-length sequences are padded and masked so that padded target frames do not contribute to training or evaluation.

For the context-enabled models, up to five nearest players are selected using their observed positions at the target player's final observation. Their histories, relative spatial information, and role and team-side indicators provide additional context.

### Data split

| Partition | Weeks | Purpose |
| --- | --- | --- |
| Training | 1–12 | Model fitting |
| Validation | 13–15 | Early stopping and checkpoint selection |
| Testing | 16–18 | Held-out performance evaluation |

## Forecasting models

| Model | Description |
| --- | --- |
| Constant Velocity | Extrapolates the player's last observed velocity without learning model parameters. |
| Single-Player GRU | Encodes the target player's history and predicts future positions sequentially using a GRU encoder–decoder. |
| GRU + Attention | Extends the recurrent architecture with neighboring-player encodings and additive attention. |
| Transformer | Uses temporal and spatial attention with parallel future queries to predict the trajectory. The implementation includes multi-head latent attention, rotary positional embeddings, and RMS normalization. |

The neural models learn corrections to the constant-velocity forecast. The main experiment evaluates the architectures on the same validation and test trajectories. The single-player GRU uses individual motion and static context, while the GRU + Attention and Transformer also receive neighboring-player histories.

## Training configuration

The central configuration is defined in `nfl/config.py`.

| Parameter | Value |
| --- | --- |
| Random seed | 55 |
| Maximum history length | 30 frames |
| Neighboring players | 5 |
| Hidden dimension | 128 |
| Layers | 2 |
| Dropout | 0.20 |
| Transformer attention heads | 4 |
| Transformer latent dimension | 64 |
| Batch size | 128 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Weight decay | 0.00001 |
| Maximum epochs | 35 |
| Early stopping patience | 7 epochs |
| Gradient clipping | 1.0 |
| GRU training teacher forcing | 0.50 |
| Validation and test teacher forcing | 0.0 |

Training minimizes masked coordinate mean squared error. The checkpoint with the best validation RMSE is restored before evaluation. The Transformer predicts future frames in parallel and does not require teacher forcing. CUDA is selected automatically when available; otherwise, training runs on the CPU.

## Evaluation and statistical analysis

All reported errors are measured in yards. Lower values indicate better prediction accuracy.

- **RMSE:** Root mean squared coordinate error across valid future x and y coordinates.
- **ADE:** Mean Euclidean distance between predicted and observed positions across valid future frames.
- **FDE:** Mean Euclidean distance at the final valid frame of each trajectory.

Performance is evaluated overall and by player role, forecast horizon, and receiver separation. Receiver separation is based on the distance to the nearest defender at release, grouped into 0–2, 2–5, and 5+ yard categories.

The main statistical comparisons use 2,000 paired game-level bootstrap repetitions and 95% percentile confidence intervals. Complete games are sampled with replacement, and the same resampled games are used for both models in each comparison. The statistic is the candidate model's RMSE minus the reference model's RMSE. A confidence interval entirely below zero supports lower error for the candidate; an interval containing zero is inconclusive. The exploratory baseline analysis also uses a 500-repetition game bootstrap.

## Ball-landing ablation

The ablation evaluates the contribution of the football's destination to the single-player GRU. It compares two versions of the same model:

| Variant | Ball-landing information |
| --- | --- |
| GRU with ball landing | Relative x and y landing coordinates included |
| GRU without ball landing | Both relative landing-coordinate channels set to zero |

The ablation retains the input dimensions, remaining features, architecture, data split, seed, and training settings. The no-ball model is trained with those channels masked and is evaluated on the same trajectories as the with-ball model. The main runner reuses its trained single-player GRU as the comparison model, requiring only one additional fit.

The paired difference is RMSE without ball landing minus RMSE with ball landing. A positive difference indicates greater prediction error after removing the feature. An interval entirely above zero supports a benefit from ball-landing information. Role-specific and horizon-specific results help identify where the feature contributes most.

## Project structure

```text
NFL_Experiment/
├── run.py
├── run_ablation.py
├── Original_Notebook.ipynb
├── README.md
├── requirements.txt
├── nfl-big-data-bowl-2026-prediction.zip
├── nfl/
│   ├── __init__.py
│   ├── config.py
│   ├── data.py
│   ├── preprocessing.py
│   ├── dataset.py
│   ├── context.py
│   ├── eda.py
│   ├── encoder_gru.py
│   ├── decoder_gru.py
│   ├── seq2seq.py
│   ├── attention.py
│   ├── rms_norm.py
│   ├── rope.py
│   ├── latent_attention.py
│   ├── transformer.py
│   ├── training.py
│   ├── experiments.py
│   ├── evaluation.py
│   └── ablation.py
└── tests/
    ├── test_ablation.py
    └── test_runner.py
```

| Component | Responsibility |
| --- | --- |
| `config.py` | Central experimental settings and seed initialization |
| `data.py`, `preprocessing.py` | Weekly data loading, validation, trajectory construction, and partitioning |
| `dataset.py`, `context.py` | PyTorch datasets, batching, padding, masks, and neighboring-player features |
| `encoder_gru.py`, `decoder_gru.py`, `seq2seq.py`, `attention.py` | Recurrent forecasting architectures |
| `transformer.py`, `latent_attention.py`, `rope.py`, `rms_norm.py` | Transformer architecture and supporting layers |
| `training.py`, `experiments.py` | Optimization, checkpoint selection, and model training orchestration |
| `eda.py`, `evaluation.py`, `ablation.py` | Exploratory analysis, performance metrics, statistical comparisons, and figures |

## Setup and execution

Use Python 3.10 or later. A CUDA-enabled PyTorch environment and sufficient system memory are recommended for full-dataset training.

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

Keep the included dataset ZIP in the project directory, or place the extracted dataset there under `nfl-big-data-bowl-2026-prediction/`. The runner automatically extracts the 36 weekly CSV files when needed. The dataset can also be specified with `--data-dir`.

### Complete experiment

```bash
python -u run.py
```

This executes data loading, exploratory analysis, preprocessing, training of the three primary models, evaluation, statistical analysis, and the ball-landing ablation. Four neural models are trained in total. Individual model modules do not need to be executed separately.

For a custom dataset location:

```bash
python -u run.py --data-dir /path/to/nfl-big-data-bowl-2026-prediction
```

To run only the three primary models:

```bash
python -u run.py --original-only
```

### Standalone ablation

```bash
python -u run_ablation.py
```

This trains the with-ball and without-ball GRU variants independently of the main experiment. If a compatible validation-selected with-ball GRU checkpoint is available, it can be reused:

```bash
python -u run_ablation.py --baseline-checkpoint results/nfl_single_player_gru_best.pt
```

Only checkpoints created with matching data, preprocessing, architecture, and training settings should be reused. A checkpoint named `nfl_single_player_gru_best.pt` placed beside the standalone runner is also detected automatically.

## Generated outputs

The main experiment saves its outputs to `results/`. If that directory already contains files, a new numbered directory such as `results_02/` is created automatically. The standalone ablation saves to `ablation_results/` using the same numbering convention.

| Location | Contents |
| --- | --- |
| `results/run_config.json` | Experiment settings and runtime information |
| `results/*.pt` | Validation-selected model checkpoints |
| `results/*_learning_curves.csv` | Epoch-level training and validation RMSE |
| `results/figures/` | EDA figures, baseline analysis, learning curves, model comparisons, subgroup analysis, and bootstrap tables and plots |
| `results/ablation/` | Ablation metrics, checkpoint, learning curves, configuration, and comparison figures |

Key evaluation tables in `results/figures/` include `validation_model_comparison.csv`, `test_model_comparison.csv`, `test_role_breakdown.csv`, `test_horizon_breakdown.csv`, `test_coverage_breakdown.csv`, and `research_question_results.csv`.

The ablation produces the following comparison figures and corresponding CSV tables:

- `ball_landing_ablation.png` — validation and test RMSE, ADE, and FDE.
- `ball_landing_bootstrap.png` — paired RMSE differences and confidence intervals.
- `ball_landing_horizon.png` — held-out error by forecast horizon.
- `ball_landing_role.png` — held-out error by player role.
- `gru_without_ball_learning_curves.png` — training and validation learning curves.

The four ablation comparison figures are also saved in SVG format for use in reports and presentations.

## Verification

The following diagnostic tests can be run independently of the main experiment:

```bash
python tests/test_ablation.py
python tests/test_runner.py
```

The first checks ablation and checkpoint reuse on synthetic data. The second checks the complete pipeline using a small sample of actual NFL plays from all 18 weeks and reduced training settings. These tests verify execution and output generation, not full-dataset model performance.

## Scope and limitations

The experiment evaluates the historical 2023 season under the competition's supplied-input assumptions. Ball-landing coordinates and forecast duration are provided inputs, so the main experiment should not be interpreted as prediction without knowledge of pass destination or duration. The ablation isolates the two landing-coordinate channels only. Exploratory analysis uses all 18 weeks; fitted models are selected using validation RMSE rather than test RMSE. The game-level confidence intervals describe variation across games conditional on a single fitted model per architecture, not variation across training seeds. Differences in parameter counts, input context, and decoding mechanisms are part of the architecture comparison. Fixed teacher forcing can also create a training–inference mismatch for recurrent models. Exact numerical reproducibility can vary across hardware and software environments.

## References

- [NFL Big Data Bowl 2026 — Prediction](https://www.kaggle.com/competitions/nfl-big-data-bowl-2026-prediction)
- `Original_Notebook.ipynb` — notebook implementation underlying the project.
