import copy
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from .config import DEVICE, LR, CLIP, MAX_EPOCHS, PATIENCE, TEACHER_FORCING_RATIO

def masked_coordinate_mse(pred, tgt, mask):

    squared_xy = (pred - tgt).square().sum(dim=-1)

    return (
        (squared_xy * mask).sum()
        / (2.0 * mask.sum().clamp_min(1))
    )

def train(model, iterator, optimizer, clip, teacher_forcing_ratio=0.5):

    model.train()

    total_squared_error = 0.0
    total_valid_frames = 0

    for batch in iterator:

        src = batch["history"].to(DEVICE)
        src_lengths = batch["history_lengths"]
        static = batch["static"].to(DEVICE)
        velocity = batch["velocity"].to(DEVICE)
        tgt = batch["target"].to(DEVICE)
        mask = batch["mask"].to(DEVICE)
        horizon = batch["horizon"]

        optimizer.zero_grad()

        predictions = model(
            src, src_lengths, static, velocity, horizon,
            tgt=tgt,
            target_mask=mask,
            teacher_forcing_ratio=teacher_forcing_ratio
        )

        loss = masked_coordinate_mse(predictions, tgt, mask)

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(), clip
        )

        optimizer.step()

        n = mask.sum().item()

        total_squared_error += loss.item() * (2 * n)
        total_valid_frames += n

    return (
        total_squared_error / (2 * total_valid_frames)
    ) ** 0.5

@torch.no_grad()
def evaluate(model, iterator):

    model.eval()

    total_squared_error = 0.0
    total_valid_frames = 0

    for batch in iterator:

        src = batch["history"].to(DEVICE)
        src_lengths = batch["history_lengths"]
        static = batch["static"].to(DEVICE)
        velocity = batch["velocity"].to(DEVICE)
        tgt = batch["target"].to(DEVICE)
        mask = batch["mask"].to(DEVICE)

        predictions = model(
            src,
            src_lengths,
            static,
            velocity,
            batch["horizon"],
            teacher_forcing_ratio=0.0
        )

        loss = masked_coordinate_mse(predictions, tgt, mask)

        n = mask.sum().item()

        total_squared_error += loss.item() * (2 * n)
        total_valid_frames += n

    return (
        total_squared_error / (2 * total_valid_frames)
    ) ** 0.5

def fit_gru(model, train_loader, val_loader, checkpoint, save_figure, figure_name="gru_learning_curves.png"):
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LR,
        weight_decay=1e-5
    )

    CLIP = 1.0

    learning_history = []
    best_valid_rmse = float("inf")
    best_state = None
    stale = 0

    for epoch in range(1, MAX_EPOCHS + 1):

        train_rmse = train(
            model,
            train_loader,
            optimizer,
            CLIP,
            teacher_forcing_ratio=TEACHER_FORCING_RATIO
        )

        valid_rmse = evaluate(model, val_loader)

        learning_history.append({
            "epoch": epoch,
            "train_rmse": train_rmse,
            "val_rmse": valid_rmse
        })

        print(
            f"Epoch {epoch:02d} | "
            f"Train RMSE: {train_rmse:.4f} | "
            f"Val RMSE: {valid_rmse:.4f}"
        )

        if valid_rmse < best_valid_rmse - 1e-5:

            best_valid_rmse = valid_rmse
            best_state = copy.deepcopy(model.state_dict())

            torch.save(best_state, checkpoint)
            stale = 0

        else:

            stale += 1

            if stale >= PATIENCE:
                print("Early stopping.")
                break

    model.load_state_dict(best_state)

    learning_df = pd.DataFrame(learning_history)

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(
        learning_df["epoch"],
        learning_df["train_rmse"],
        label="Training (teacher-forced)"
    )

    ax.plot(
        learning_df["epoch"],
        learning_df["val_rmse"],
        label="Validation (free-running)"
    )

    ax.set(
        xlabel="Epoch",
        ylabel="RMSE (yards)",
        title="Single-Player GRU Learning Curves"
    )

    ax.legend()
    plt.tight_layout()

    save_figure(fig, figure_name)
    plt.show()

    print("Best validation RMSE:", best_valid_rmse)
    return learning_df

def predict_batch(net, batch, use_context=False, teacher_forcing_ratio=0.0):
    args = [batch['history'].to(DEVICE), batch['history_lengths'],
            batch['static'].to(DEVICE), batch['velocity'].to(DEVICE), batch['horizon']]
    if use_context:
        args += [batch['neighbors'].to(DEVICE), batch['neighbor_lengths']]
    kwargs = {'teacher_forcing_ratio': teacher_forcing_ratio}
    if net.training and teacher_forcing_ratio > 0:
        kwargs.update(tgt=batch['target'].to(DEVICE), target_mask=batch['mask'].to(DEVICE))
    return net(*args, **kwargs)

def run_epoch(net, loader, optimizer=None, teacher_forcing_ratio=0.0):
    net.train(optimizer is not None)
    sse, frames = 0.0, 0
    with torch.set_grad_enabled(optimizer is not None):
        for batch in loader:
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            pred = predict_batch(net, batch, True, teacher_forcing_ratio)
            target, mask = batch['target'].to(DEVICE), batch['mask'].to(DEVICE)
            loss = masked_coordinate_mse(pred, target, mask)
            if optimizer is not None:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), CLIP)
                optimizer.step()
            n = int(mask.sum().item())
            sse += loss.item() * 2*n
            frames += n
    return np.sqrt(sse / (2*frames))

def fit_context_model(net, name, checkpoint, teacher_forcing_ratio, context_train_loader, context_val_loader):
    optimizer = torch.optim.Adam(net.parameters(), lr=LR, weight_decay=1e-5)
    best, stale, best_state = float('inf'), 0, None
    history = []
    for epoch in range(1, MAX_EPOCHS+1):
        tr = run_epoch(net, context_train_loader, optimizer, teacher_forcing_ratio)
        va = run_epoch(net, context_val_loader)
        history.append({'epoch':epoch, 'train_rmse':tr, 'val_rmse':va})
        print(f'{name} | Epoch {epoch:02d} | Train RMSE: {tr:.4f} | Val RMSE: {va:.4f}')
        if va < best - 1e-5:
            best, stale = va, 0
            best_state = copy.deepcopy(net.state_dict())
            torch.save(best_state, checkpoint)
        else:
            stale += 1
            if stale >= PATIENCE:
                print('Early stopping.')
                break
    if best_state is None:
        raise RuntimeError(f'{name} did not produce a finite validation loss')
    net.load_state_dict(best_state)
    return pd.DataFrame(history)
