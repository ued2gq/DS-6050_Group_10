from pathlib import Path
import re
import shutil
import warnings
import zipfile

import pandas as pd
from IPython.display import display
from .config import PLAYER_KEYS, PLAY_KEYS, FRAME_KEYS


def resolve_data_dir(path):
    path = Path(path).expanduser().resolve()
    if path.is_dir():
        return path
    archive = path if path.suffix == '.zip' else path.with_suffix('.zip')
    if not archive.is_file():
        raise FileNotFoundError(f"Dataset not found: {path} or {archive}")
    target = archive.with_suffix('')
    train = target / 'train'
    train.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        members = {}
        for member in z.infolist():
            name = Path(member.filename).name
            if re.fullmatch(r'(input|output)_2023_w\d{2}\.csv', name) and not member.is_dir():
                if name in members:
                    raise ValueError(f'Duplicate weekly CSV in archive: {name}')
                members[name] = member
        expected = {f'{side}_2023_w{w:02d}.csv' for w in range(1, 19) for side in ('input','output')}
        if not expected.issubset(members):
            raise ValueError('The archive is missing weekly files.')
        for name in sorted(expected):
            with z.open(members[name]) as src, (train / name).open('wb') as dst:
                shutil.copyfileobj(src, dst)
    return target

def load_data(data_dir):
    DATA_DIR = resolve_data_dir(data_dir)
    TRAIN_DIR = DATA_DIR / "train" if (DATA_DIR / "train").is_dir() else DATA_DIR
    WEEKS_TO_LOAD = None
    input_files = {
        int(match.group(1)): p
        for p in sorted(TRAIN_DIR.glob("input_2023_w*.csv"))
        if (match := re.fullmatch(r"input_2023_w(\d{2})\.csv", p.name))
    }
    output_files = {
        int(match.group(1)): p
        for p in sorted(TRAIN_DIR.glob("output_2023_w*.csv"))
        if (match := re.fullmatch(r"output_2023_w(\d{2})\.csv", p.name))
    }

    if not input_files or not output_files:
        raise FileNotFoundError(
            f"Could not find 2023 weekly input/output files in {TRAIN_DIR}. "
            "Edit DATA_DIR in Code chunk 2 after extracting the Kaggle ZIP."
        )

    available_weeks = sorted(set(input_files).intersection(output_files))
    missing_pairs = sorted(set(input_files).symmetric_difference(output_files))
    if missing_pairs:
        warnings.warn(f"Weeks missing a matching input/output file: {missing_pairs}")

    selected_weeks = available_weeks if WEEKS_TO_LOAD is None else [
        w for w in WEEKS_TO_LOAD if w in available_weeks
    ]
    if not selected_weeks:
        raise ValueError(f"None of WEEKS_TO_LOAD={WEEKS_TO_LOAD} has a complete pair. Available: {available_weeks}")

    manifest = pd.DataFrame({
        "week": selected_weeks,
        "input_path": [str(input_files[w]) for w in selected_weeks],
        "output_path": [str(output_files[w]) for w in selected_weeks],
    })
    display(manifest)
    print("Weeks selected:", selected_weeks, "| All paired weeks found:", available_weeks)

    input_parts, output_parts = [], []
    for w in selected_weeks:
        x = pd.read_csv(input_files[w], low_memory=False)
        y = pd.read_csv(output_files[w], low_memory=False)
        x["week"] = w
        y["week"] = w
        input_parts.append(x)
        output_parts.append(y)
        print(f"Week {w:02d}: {len(x):,} input rows; {len(y):,} output rows")

    input_df = pd.concat(input_parts, ignore_index=True)
    output_df = pd.concat(output_parts, ignore_index=True)
    del input_parts, output_parts

    REQ_IN = {
        "week", "game_id", "play_id", "nfl_id", "frame_id", "x", "y", "s", "a", "dir",
        "player_to_predict", "player_role", "player_side", "num_frames_output", "ball_land_x", "ball_land_y",
    }
    REQ_OUT = {"week", "game_id", "play_id", "nfl_id", "frame_id", "x", "y"}
    for name, df, required in (("input", input_df, REQ_IN), ("output", output_df, REQ_OUT)):
        missing = sorted(required - set(df.columns))
        if missing:
            raise ValueError(f"Missing required {name} columns: {missing}. Review the dataset/version.")

    #Convert potentially string-encoded booleans to a bool column.
    input_df["player_to_predict"] = (
        input_df["player_to_predict"].astype(str).str.strip().str.lower().isin(["true", "1", "yes"])
    )

    for name, df in (("Input", input_df), ("Output", output_df)):
        print(f"\n{name}: {df.shape[0]:,} rows × {df.shape[1]} columns")
        print(f"Approximate pandas memory: {df.memory_usage(deep=True).sum()/1024**2:.1f} MiB")
        display(df.head(3))

    PLAYER_KEYS = ["week", "game_id", "play_id", "nfl_id"]
    PLAY_KEYS = ["week", "game_id", "play_id"]
    FRAME_KEYS = PLAYER_KEYS + ["frame_id"]

    def schema_report(df):
        return pd.DataFrame({
            "dtype": df.dtypes.astype(str),
            "missing_count": df.isna().sum(),
            "missing_pct": (df.isna().mean() * 100).round(2),
            "n_unique": df.nunique(dropna=True),
        }).sort_values("missing_pct", ascending=False)

    print("INPUT SCHEMA")
    display(schema_report(input_df))
    print("OUTPUT SCHEMA")
    display(schema_report(output_df))

    print("Unique games:", input_df[["week", "game_id"]].drop_duplicates().shape[0])
    print("Unique plays:", input_df[PLAY_KEYS].drop_duplicates().shape[0])
    print("Unique input player sequences:", input_df[PLAYER_KEYS].drop_duplicates().shape[0])
    print("Unique output player sequences:", output_df[PLAYER_KEYS].drop_duplicates().shape[0])
    print("Duplicate input frame keys:", int(input_df.duplicated(FRAME_KEYS).sum()))
    print("Duplicate output frame keys:", int(output_df.duplicated(FRAME_KEYS).sum()))

    if input_df.duplicated(FRAME_KEYS).any() or output_df.duplicated(FRAME_KEYS).any():
        raise ValueError("Duplicate tracking keys detected; inspect them before merging or scoring.")
    return input_df, output_df, selected_weeks
