from pathlib import Path
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from IPython.display import display
from .config import (DEVICE, SEED, FPS, INPUT_DIM, STATIC_DIM, HID_DIM, N_LAYERS,
                     DROPOUT, TEACHER_FORCING_RATIO, N_HEADS, D_LATENT, reset_seed)
from .dataset import make_loaders, context_loader
from .encoder_gru import EncoderGRU
from .decoder_gru import DecoderGRU
from .seq2seq import Seq2Seq
from .context import attach_neighbor_context
from .attention import AttentionSeq2Seq
from .transformer import TrajectoryTransformer
from .training import fit_gru, fit_context_model, predict_batch
from .evaluation import score_models, score_summary

def initialize_gru(sample_batch):
    enc = EncoderGRU(
        INPUT_DIM, HID_DIM, N_LAYERS, DROPOUT
    ).to(DEVICE)

    dec = DecoderGRU(
        STATIC_DIM, HID_DIM, N_LAYERS, DROPOUT
    ).to(DEVICE)

    model = Seq2Seq(enc, dec, DEVICE).to(DEVICE)

    print(
        "Trainable parameters:",
        sum(p.numel() for p in model.parameters() if p.requires_grad)
    )

    # Test forward pass
    with torch.no_grad():

        b = sample_batch

        pred = model(
            b["history"].to(DEVICE),
            b["history_lengths"],
            b["static"].to(DEVICE),
            b["velocity"].to(DEVICE),
            b["horizon"],
            teacher_forcing_ratio=0.0
        )

        assert pred.shape == b["target"].shape

    print("Forward pass successful:", pred.shape)
    return model

def run_single_gru(train_records, val_records, test_records, output_dir, save_figure):
    train_loader, val_loader, test_loader, sample_batch = make_loaders(train_records, val_records, test_records)
    model = initialize_gru(sample_batch)
    learning_df = fit_gru(model, train_loader, val_loader, output_dir / "nfl_single_player_gru_best.pt", save_figure)
    val_predictions = score_models(model, val_loader)

    comparison = pd.DataFrame([
        {
            "Model": "Constant Velocity",
            **score_summary(val_predictions, "cv")
        },
        {
            "Model": "Single-Player GRU",
            **score_summary(val_predictions, "gru")
        }
    ])

    print("Validation performance (yards)")
    display(comparison.round(4))

    # Role comparison
    role_results = []

    for role, subset in val_predictions.groupby("role"):

        for name, prefix in [
            ("Constant Velocity", "cv"),
            ("Single-Player GRU", "gru")
        ]:

            role_results.append({
                "Role": role,
                "Model": name,
                **score_summary(subset, prefix)
            })

    role_breakdown = pd.DataFrame(role_results)

    display(role_breakdown.round(4))


    # Forecast-horizon comparison
    horizon_results = []

    for step, subset in val_predictions.groupby("frame_id"):

        for name, prefix in [
            ("Constant Velocity", "cv"),
            ("Single-Player GRU", "gru")
        ]:

            dx = subset[f"{prefix}_x"] - subset["actual_x"]
            dy = subset[f"{prefix}_y"] - subset["actual_y"]

            squared_error = dx**2 + dy**2

            horizon_results.append({
                "Frame": step,
                "Seconds": step / FPS,
                "Model": name,
                "RMSE": np.sqrt(squared_error.mean() / 2),
                "ADE": np.sqrt(squared_error).mean(),
                "Frames": len(subset)
            })

    horizon_breakdown = pd.DataFrame(horizon_results)


    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

    # Error by horizon
    for name, group in horizon_breakdown.groupby("Model"):

        axes[0].plot(
            group["Seconds"],
            group["RMSE"],
            label=name
        )

    axes[0].set(
        xlabel="Seconds After Throw",
        ylabel="RMSE (yards)",
        title="Prediction Error by Forecast Horizon"
    )

    axes[0].legend()


    # Error by role
    focus = role_breakdown[
        role_breakdown["Role"].isin([
            "Targeted Receiver",
            "Defensive Coverage"
        ])
    ]

    role_plot = focus.pivot(
        index="Role",
        columns="Model",
        values="RMSE"
    )

    role_plot.plot.bar(ax=axes[1], rot=0)

    axes[1].set(
        xlabel="Player Role",
        ylabel="RMSE (yards)",
        title="Prediction Error by Player Role"
    )

    plt.tight_layout()
    save_figure(fig, "gru_role_horizon_comparison.png")
    plt.show()
    return model, learning_df

def run_context_models(all_records, input_df, train_records, val_records, test_records, learning_df, output_dir, save_figure):
    attach_neighbor_context(all_records, input_df)
    print('Trajectories with context:', sum((r['neighbor_lengths'] > 0).any() for r in all_records))
    print('Average available neighbors:', np.mean([(r['neighbor_lengths'] > 0).sum() for r in all_records]))
    context_train_loader = context_loader(train_records, True)
    context_val_loader = context_loader(val_records)
    context_test_loader = context_loader(test_records)
    print('Neighbor tensor:', next(iter(context_val_loader))['neighbors'].shape)
    reset_seed()
    attention_model = AttentionSeq2Seq(INPUT_DIM, STATIC_DIM, HID_DIM, N_LAYERS, DROPOUT).to(DEVICE)
    reset_seed()
    transformer_model = TrajectoryTransformer(INPUT_DIM, STATIC_DIM, HID_DIM, N_HEADS,
                                              D_LATENT, N_LAYERS, DROPOUT).to(DEVICE)

    # Check shapes and finite predictions before beginning expensive training.
    b = next(iter(context_val_loader))
    for name, net in [('GRU + Attention', attention_model), ('Transformer', transformer_model)]:
        net.eval()
        with torch.no_grad():
            pred = predict_batch(net, b, True)
        assert pred.shape == b['target'].shape and torch.isfinite(pred).all()
        print(name, '| parameters:', sum(p.numel() for p in net.parameters() if p.requires_grad),
              '| output:', tuple(pred.shape))

    reset_seed()
    context_train_loader.generator.manual_seed(SEED)
    attention_learning = fit_context_model(attention_model, 'GRU + Attention',
                                            output_dir / 'nfl_attention_gru_best.pt', TEACHER_FORCING_RATIO, context_train_loader, context_val_loader)

    reset_seed()
    context_train_loader.generator.manual_seed(SEED)
    transformer_learning = fit_context_model(transformer_model, 'Transformer',
                                              output_dir / 'nfl_transformer_best.pt', 0.0, context_train_loader, context_val_loader)

    fig, ax = plt.subplots(figsize=(9,5))
    for name, hist in [('Single-Player GRU', learning_df), ('GRU + Attention', attention_learning),
                       ('Transformer', transformer_learning)]:
        ax.plot(hist['epoch'], hist['val_rmse'], label=name)
    ax.set(xlabel='Epoch', ylabel='Validation RMSE (yards)', title='Validation Learning Curves')
    ax.legend()
    plt.tight_layout()
    save_figure(fig, 'all_model_learning_curves.png')
    plt.show()
    return attention_model, transformer_model, context_val_loader, context_test_loader, attention_learning, transformer_learning
