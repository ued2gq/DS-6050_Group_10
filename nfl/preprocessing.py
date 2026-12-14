import numpy as np
import pandas as pd
from .config import PLAYER_KEYS, FRAME_KEYS, HISTORY_STEPS, TRAIN_WEEKS, VAL_WEEKS, TEST_WEEKS

def make_gru_records(input_df, output_df):

    target_input = input_df.loc[
        input_df["player_to_predict"].eq(True)
    ].sort_values(FRAME_KEYS)

    grouped_future = output_df.groupby(PLAYER_KEYS, sort=False)
    future_keys = grouped_future.indices

    records = []
    skipped = 0

    for key, track in target_input.groupby(PLAYER_KEYS, sort=False):

        if key not in future_keys:
            skipped += 1
            continue

        history = track.tail(HISTORY_STEPS)

        if len(history) < 2:
            skipped += 1
            continue

        fut = grouped_future.get_group(key).sort_values("frame_id")
        last = history.iloc[-1]

        if pd.isna(last["num_frames_output"]):
            skipped += 1
            continue

        H = int(last["num_frames_output"])

        if H < 1:
            skipped += 1
            continue

        required = ["x", "y", "s", "a", "dir", "o", "frame_id"]

        if (
            history[required].isna().any().any()
            or pd.isna(last["ball_land_x"])
            or pd.isna(last["ball_land_y"])
        ):
            skipped += 1
            continue

        release = np.array(
            [float(last["x"]), float(last["y"])],
            dtype=np.float32
        )

        xy = history[["x", "y"]].to_numpy(dtype=np.float32)
        frames = history["frame_id"].to_numpy(dtype=np.float32)

        gaps = np.diff(frames)

        if np.any(gaps <= 0):
            skipped += 1
            continue

        # Observed velocity, yards per frame
        velocity = np.zeros_like(xy)
        velocity[1:] = np.diff(xy, axis=0) / gaps[:, None]
        velocity[0] = velocity[1]

        direction = np.deg2rad(
            history["dir"].to_numpy(dtype=np.float32)
        )

        orientation = np.deg2rad(
            history["o"].to_numpy(dtype=np.float32)
        )

        x_hist = np.column_stack([
            (xy[:, 0] - release[0]) / 10.0,
            (xy[:, 1] - release[1]) / 10.0,
            history["s"].to_numpy(dtype=np.float32) / 10.0,
            history["a"].to_numpy(dtype=np.float32) / 10.0,
            np.sin(direction),
            np.cos(direction),
            np.sin(orientation),
            np.cos(orientation),
            velocity[:, 0],
            velocity[:, 1]
        ]).astype(np.float32)

        role = str(last["player_role"])

        static = np.array([
            (float(last["ball_land_x"]) - release[0]) / 30.0,
            (float(last["ball_land_y"]) - release[1]) / 30.0,
            H / 50.0,
            float(role == "Targeted Receiver"),
            float(role == "Defensive Coverage")
        ], dtype=np.float32)

        target = np.zeros((H, 2), dtype=np.float32)
        target_mask = np.zeros(H, dtype=bool)

        steps = pd.to_numeric(
            fut["frame_id"], errors="coerce"
        ).to_numpy()

        actual_xy = fut[["x", "y"]].to_numpy(dtype=np.float32)

        for step, pos in zip(steps, actual_xy):

            if (
                np.isfinite(step)
                and int(step) == step
                and 1 <= int(step) <= H
                and np.isfinite(pos).all()
            ):
                idx = int(step) - 1
                target[idx] = pos - release
                target_mask[idx] = True

        if not target_mask.any():
            skipped += 1
            continue

        records.append({
            "history": x_hist,
            "static": static,
            "velocity": velocity[-1].copy(),
            "target": target,
            "target_mask": target_mask,
            "horizon": H,
            "week": int(key[0]),
            "game_id": int(key[1]),
            "play_id": int(key[2]),
            "nfl_id": int(key[3]),
            "role": role,
            "release": release
        })

    print(f"Prepared {len(records):,} trajectories")
    print(f"Skipped {skipped:,} trajectories")

    return records

def prepare_records(input_df, output_df):
    all_records = make_gru_records(input_df, output_df)

    train_records = [
        r for r in all_records if r["week"] in TRAIN_WEEKS
    ]

    val_records = [
        r for r in all_records if r["week"] in VAL_WEEKS
    ]

    test_records = [
        r for r in all_records if r["week"] in TEST_WEEKS
    ]

    assert all([
        len(train_records) > 0,
        len(val_records) > 0,
        len(test_records) > 0
    ])

    print("Training trajectories:", len(train_records))
    print("Validation trajectories:", len(val_records))
    print("Testing trajectories:", len(test_records))
    return all_records, train_records, val_records, test_records
