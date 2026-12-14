import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from IPython.display import display
from .config import FPS, SEED, PLAYER_KEYS, PLAY_KEYS, FRAME_KEYS

def run_eda(input_df, output_df, selected_weeks, FIG_DIR, save_figure):
    rng = np.random.default_rng(SEED)
    SAVE_FIGURES = True
    missing_pct = (input_df.isna().mean() * 100).sort_values(ascending=False)
    top_missing = missing_pct[missing_pct > 0].head(14)
    fig, ax = plt.subplots(figsize=(10, max(2.8, 0.38 * max(1, len(top_missing)))))
    if len(top_missing):
        top_missing.sort_values().plot.barh(ax=ax, color="#597da3")
        ax.set_xlabel("Missing values (% of input rows)")
    else:
        ax.text(0.5, 0.5, "No missing input values", ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()
    ax.set_title("Input data: columns with missing values")
    plt.tight_layout()
    save_figure(fig, "01_missing_values.png")
    plt.show()

    input_sorted = input_df.sort_values(FRAME_KEYS).copy()
    last_input = input_sorted.groupby(PLAYER_KEYS, sort=False).tail(1).copy()
    role_counts = pd.crosstab(
        last_input["player_role"].fillna("Missing role"),
        last_input["player_to_predict"],
    ).rename(columns={False: "Not scored", True: "Scored"})
    display(role_counts)
    ax = role_counts.plot(kind="bar", stacked=True, figsize=(10, 4.5), rot=20,
                          color=["#aeb7c2", "#2d7194"][:len(role_counts.columns)])
    ax.set_ylabel("Player–play sequences")
    ax.set_xlabel("Role on play")
    ax.set_title("Player roles and prediction flags (counted once per player/play)")
    plt.tight_layout()
    save_figure(ax.figure, "02_role_prediction_counts.png")
    plt.show()

    input_lengths = (
        input_sorted.groupby(PLAYER_KEYS, sort=False)
        .agg(input_frames=("frame_id", "nunique"), last_input_frame=("frame_id", "max"))
        .reset_index()
    )
    input_lengths = input_lengths.merge(
        last_input[PLAYER_KEYS + ["player_role", "player_to_predict", "num_frames_output"]],
        on=PLAYER_KEYS, validate="one_to_one"
    )
    output_lengths = (
        output_df.groupby(PLAYER_KEYS, sort=False)
        .agg(actual_output_frames=("frame_id", "nunique"), max_output_frame=("frame_id", "max"))
        .reset_index()
    )
    sequence_lengths = input_lengths.merge(output_lengths, on=PLAYER_KEYS, how="left", validate="one_to_one")
    scored_lengths = sequence_lengths.loc[sequence_lengths["player_to_predict"]].copy()
    scored_lengths["num_frames_output"] = pd.to_numeric(scored_lengths["num_frames_output"], errors="coerce")
    scored_lengths["complete_target"] = (
        (scored_lengths["actual_output_frames"] == scored_lengths["num_frames_output"]) &
        (scored_lengths["max_output_frame"] == scored_lengths["num_frames_output"])
    )
    print("Scored player-sequence completeness:")
    display(scored_lengths["complete_target"].value_counts(dropna=False).rename("sequences"))
    print("\nLength summary (frames):")
    display(scored_lengths[["input_frames", "num_frames_output", "actual_output_frames"]].describe())

    fig, axs = plt.subplots(1, 2, figsize=(12, 4.4))
    axs[0].hist(scored_lengths["input_frames"].dropna(), bins=25, color="#3a779b", edgecolor="white")
    axs[0].set(title="Available pre-throw history", xlabel="Frames per player", ylabel="Scored player sequences")
    axs[1].hist(scored_lengths["num_frames_output"].dropna(), bins=25, color="#b57744", edgecolor="white")
    axs[1].set(title="Requested forecast horizon", xlabel="Future frames (× 0.1 s)", ylabel="Scored player sequences")
    plt.tight_layout()
    save_figure(fig, "03_sequence_lengths.png")
    plt.show()

    play_player_counts = (
        last_input.groupby(PLAY_KEYS, sort=False)
        .agg(observed_players=("nfl_id", "nunique"), scored_players=("player_to_predict", "sum"))
        .reset_index()
    )
    display(play_player_counts[["observed_players", "scored_players"]].describe())
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.hist(play_player_counts["observed_players"], bins=np.arange(0, 25) - .5,
            alpha=0.7, label="Observed players", color="#447ca0")
    ax.hist(play_player_counts["scored_players"], bins=np.arange(0, 25) - .5,
            alpha=0.7, label="Scored players", color="#d68b52")
    ax.set(xlabel="Players per play", ylabel="Plays", title="Available agent count versus prediction count")
    ax.legend()
    plt.tight_layout()
    save_figure(fig, "04_players_per_play.png")
    plt.show()

    focus_roles = ["Targeted Receiver", "Defensive Coverage"]
    motion = last_input[last_input["player_role"].isin(focus_roles)].copy()
    for c in ["s", "a"]:
        motion[c] = pd.to_numeric(motion[c], errors="coerce")
    display(motion.groupby("player_role")[["s", "a"]].agg(["count", "mean", "median", "std"]).round(3))

    fig, axs = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, col, ylabel in zip(axs, ["s", "a"], ["Speed (yards/s)", "Acceleration (yards/s²)"]):
        groups = [motion.loc[motion["player_role"] == r, col].dropna().values for r in focus_roles]
        ax.boxplot(groups, tick_labels=focus_roles, showfliers=False)
        ax.set(ylabel=ylabel, title=f"{col} at pass release (outliers hidden)")
        ax.tick_params(axis="x", rotation=12)
    plt.tight_layout()
    save_figure(fig, "05_release_motion_by_role.png")
    plt.show()

    # Optional explicit choice: provide both game and play ID, or leave as None.
    EXAMPLE_GAME_ID = None
    EXAMPLE_PLAY_ID = None

    receiver_plays = last_input.loc[
        last_input["player_role"].eq("Targeted Receiver") & last_input["player_to_predict"], PLAY_KEYS
    ].drop_duplicates()
    if EXAMPLE_GAME_ID is None or EXAMPLE_PLAY_ID is None:
        candidates = receiver_plays if not receiver_plays.empty else last_input[PLAY_KEYS].drop_duplicates()
        chosen = candidates.iloc[int(rng.integers(len(candidates)))]
    else:
        candidates = last_input.loc[
            last_input["game_id"].eq(EXAMPLE_GAME_ID) & last_input["play_id"].eq(EXAMPLE_PLAY_ID), PLAY_KEYS
        ].drop_duplicates()
        if candidates.empty:
            raise ValueError("Selected game/play does not appear in the loaded weeks.")
        chosen = candidates.iloc[0]
    example_week, example_game, example_play = (int(chosen[k]) for k in PLAY_KEYS)

    play_in = input_sorted.loc[
        input_sorted["week"].eq(example_week) & input_sorted["game_id"].eq(example_game) & input_sorted["play_id"].eq(example_play)
    ].copy()
    play_out = output_df.loc[
        output_df["week"].eq(example_week) & output_df["game_id"].eq(example_game) & output_df["play_id"].eq(example_play)
    ].copy()
    print(f"Example: week {example_week}, game {example_game}, play {example_play}")
    print(f"Observed players: {play_in['nfl_id'].nunique()} | Output players: {play_out['nfl_id'].nunique()}")

    def draw_field(ax):
        ax.set_facecolor("#f5faf3")
        ax.add_patch(Rectangle((0, 0), 120, 53.3, color="#e4f0e2", zorder=0))
        ax.add_patch(Rectangle((0, 0), 10, 53.3, color="#cbdcce", alpha=.75, zorder=0))
        ax.add_patch(Rectangle((110, 0), 10, 53.3, color="#cbdcce", alpha=.75, zorder=0))
        for xline in range(10, 111, 10):
            ax.axvline(xline, color="white", linewidth=1.5, zorder=1)
        ax.set_xlim(0, 120)
        ax.set_ylim(0, 53.3)
        ax.set_aspect("equal", adjustable="box")
        ax.set(xlabel="Field x (yards)", ylabel="Field y (yards)")
        ax.grid(False)

    def plot_example_play(play_in, play_out):
        fig, ax = plt.subplots(figsize=(13, 6.2))
        draw_field(ax)
        for _, track in play_in.sort_values("frame_id").groupby("nfl_id"):
            ax.plot(track["x"], track["y"], color="#9da7af", alpha=.32, linewidth=1.2)
        recent = play_in.sort_values("frame_id").groupby("nfl_id").tail(1)
        rec = recent.loc[recent["player_role"].eq("Targeted Receiver") & recent["player_to_predict"]]
        if rec.empty:
            rec = recent.loc[recent["player_to_predict"]]
        rec = rec.iloc[0] if len(rec) else recent.iloc[0]
        rec_id = rec["nfl_id"]
        rec_track = play_in.loc[play_in["nfl_id"].eq(rec_id)].sort_values("frame_id")
        ax.plot(rec_track["x"], rec_track["y"], color="#b64160", linewidth=2.7, label="Receiver / chosen player: input")
        ax.scatter([rec["x"]], [rec["y"]], color="#b64160", s=50, zorder=5)
        rec_future = play_out.loc[play_out["nfl_id"].eq(rec_id)].sort_values("frame_id")
        if not rec_future.empty:
            ax.plot(rec_future["x"], rec_future["y"], "--", linewidth=2.7,
                    color="#d94c5e", label="Chosen player: actual future (evaluation only)")
        defenses = recent.loc[recent["player_role"].eq("Defensive Coverage")].copy()
        if not defenses.empty:
            defenses["dist"] = np.hypot(defenses["x"] - rec["x"], defenses["y"] - rec["y"])
            for j, defender_id in enumerate(defenses.nsmallest(3, "dist")["nfl_id"]):
                track = play_in.loc[play_in["nfl_id"].eq(defender_id)].sort_values("frame_id")
                ax.plot(track["x"], track["y"], linewidth=2, color="#256fa4",
                        label="Nearby defenders: input" if j == 0 else None)
        if pd.notna(rec["ball_land_x"]) and pd.notna(rec["ball_land_y"]):
            ax.scatter([rec["ball_land_x"]], [rec["ball_land_y"]], marker="*", s=180,
                       color="#c38c20", edgecolors="black", linewidths=.5,
                       label="Ball landing location (supplied input)", zorder=6)
        direction = rec.get("play_direction", "unknown")
        ax.set_title(f"Play {example_game}/{example_play} (week {example_week}); offense direction: {direction}")
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.12), ncol=2, fontsize=9)
        plt.tight_layout()
        return fig, rec_id

    example_fig, example_receiver_id = plot_example_play(play_in, play_out)
    save_figure(example_fig, "06_example_player_trajectories.png")
    plt.show()

    hist = play_in.loc[play_in["nfl_id"].eq(example_receiver_id)].sort_values("frame_id").copy()
    futr = play_out.loc[play_out["nfl_id"].eq(example_receiver_id)].sort_values("frame_id").copy()
    hist["relative_t_s"] = (hist["frame_id"] - hist["frame_id"].max()) / FPS
    futr["relative_t_s"] = futr["frame_id"] / FPS
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, col in zip(axs, ["x", "y"]):
        ax.plot(hist["relative_t_s"], hist[col], "o-", markersize=3, label="Observed before release")
        if not futr.empty:
            ax.plot(futr["relative_t_s"], futr[col], "o--", markersize=3, label="Actual after release")
        ax.axvline(0, color="black", linestyle=":", linewidth=1.3)
        ax.set(xlabel="Seconds relative to release", ylabel=f"{col} (yards)", title=f"Player {example_receiver_id}: {col}(t)")
    axs[0].legend()
    plt.tight_layout()
    save_figure(fig, "07_example_trajectory_timeseries.png")
    plt.show()

    def nearest_defender_features(last_positions):
        records = []
        for keys, players in last_positions.groupby(PLAY_KEYS, sort=False):
            receivers = players.loc[players["player_role"].eq("Targeted Receiver") & players["player_to_predict"]]
            defenders = players.loc[players["player_role"].eq("Defensive Coverage")]
            if receivers.empty or defenders.empty:
                continue
            D = defenders[["x", "y"]].to_numpy(dtype=float)
            dids = defenders["nfl_id"].to_numpy()
            for r in receivers.itertuples(index=False):
                distances = np.hypot(D[:, 0] - r.x, D[:, 1] - r.y)
                if not np.isfinite(distances).any():
                    continue
                ix = int(np.nanargmin(distances))
                records.append({
                    **dict(zip(PLAY_KEYS, keys)),
                    "nfl_id": r.nfl_id,
                    "nearest_defender_id": dids[ix],
                    "nearest_defender_yards": float(distances[ix]),
                    "num_coverage_defenders": len(defenders),
                })
        return pd.DataFrame.from_records(records, columns=PLAYER_KEYS + [
            "nearest_defender_id", "nearest_defender_yards", "num_coverage_defenders"
        ])

    receiver_separation = nearest_defender_features(last_input)
    print("Targeted receivers with >=1 defensive coverage player:", len(receiver_separation))
    display(receiver_separation["nearest_defender_yards"].describe().to_frame("distance (yards)"))
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.hist(receiver_separation["nearest_defender_yards"].dropna(), bins=30,
            color="#377c85", edgecolor="white")
    ax.set(xlabel="Nearest defender distance at release (yards)", ylabel="Targeted receivers",
           title="Targeted receiver separation from closest coverage defender")
    plt.tight_layout()
    save_figure(fig, "08_receiver_defender_separation.png")
    plt.show()

    # Compute previous OBSERVED input row per player; frame gaps are handled explicitly.
    previous = input_sorted.groupby(PLAYER_KEYS, sort=False)[["x", "y", "frame_id"]].shift(1)
    previous.columns = ["prev_x", "prev_y", "prev_frame_id"]
    input_with_prev = pd.concat([input_sorted, previous], axis=1)
    release = input_with_prev.groupby(PLAYER_KEYS, sort=False).tail(1).copy()
    release = release.loc[release["player_to_predict"]].copy()
    release["frame_gap"] = release["frame_id"] - release["prev_frame_id"]
    valid_history = (
        release["prev_x"].notna() & release["prev_y"].notna() & release["frame_gap"].gt(0)
    )
    release["vx_per_frame"] = np.where(
        valid_history, (release["x"] - release["prev_x"]) / release["frame_gap"], 0.0
    )
    release["vy_per_frame"] = np.where(
        valid_history, (release["y"] - release["prev_y"]) / release["frame_gap"], 0.0
    )
    release = release.rename(columns={
        "x": "release_x", "y": "release_y", "frame_id": "release_frame_id",
    })
    release_cols = PLAYER_KEYS + ["player_role", "player_side", "release_x", "release_y",
                                  "release_frame_id", "vx_per_frame", "vy_per_frame",
                                  "num_frames_output", "ball_land_x", "ball_land_y"]
    scoring = output_df.merge(
        release[release_cols], on=PLAYER_KEYS, how="inner", validate="many_to_one"
    )
    if scoring.empty:
        raise ValueError("No output frames matched scored player sequences. Inspect IDs and files.")
    # Output frame_id starts again at 1; relative to last input step 0, future displacement uses k frames.
    k = scoring["frame_id"].to_numpy(dtype=float)
    scoring["last_x"] = scoring["release_x"]
    scoring["last_y"] = scoring["release_y"]
    scoring["cv_x"] = scoring["release_x"] + k * scoring["vx_per_frame"]
    scoring["cv_y"] = scoring["release_y"] + k * scoring["vy_per_frame"]

    print(f"Scored output frames matched: {len(scoring):,} / {len(output_df):,} total output rows")
    print("Scored player sequences lacking two valid observed frames:", int((~valid_history).sum()))
    display(scoring[["week", "game_id", "play_id", "nfl_id", "frame_id",
                     "x", "y", "last_x", "last_y", "cv_x", "cv_y"]].head(6))

    for model, xc, yc in [("last", "last_x", "last_y"), ("cv", "cv_x", "cv_y")]:
        scoring[f"sqerr_{model}"] = (scoring[xc] - scoring["x"])**2 + (scoring[yc] - scoring["y"])**2
        scoring[f"dist_{model}"] = np.sqrt(scoring[f"sqerr_{model}"])

    def evaluate_subset(df):
        if df.empty:
            return pd.DataFrame(columns=["baseline", "RMSE_yards", "ADE_yards", "FDE_yards", "frames", "player_sequences"])
        final_rows = df.sort_values("frame_id").groupby(PLAYER_KEYS, sort=False).tail(1)
        rows = []
        for baseline in ["last", "cv"]:
            rows.append({
                "baseline": "Last position" if baseline == "last" else "Constant velocity",
                "RMSE_yards": np.sqrt(df[f"sqerr_{baseline}"].mean() / 2),
                "ADE_yards": df[f"dist_{baseline}"].mean(),
                "FDE_yards": final_rows[f"dist_{baseline}"].mean(),
                "frames": len(df),
                "player_sequences": len(final_rows),
            })
        return pd.DataFrame(rows)

    baseline_metrics = evaluate_subset(scoring)
    display(baseline_metrics.round(4))
    print("Note: Baselines have not been trained or optimized; these are descriptive reference results.")

    role_results = []
    for role, subset in scoring.groupby("player_role", dropna=False):
        result = evaluate_subset(subset)
        result.insert(0, "role", role)
        role_results.append(result)
    role_metrics = pd.concat(role_results, ignore_index=True)
    display(role_metrics.sort_values(["role", "baseline"]).round(3))

    plot_roles = role_metrics[role_metrics["role"].isin(focus_roles)]
    if not plot_roles.empty:
        pivot = plot_roles.pivot(index="role", columns="baseline", values="RMSE_yards")
        ax = pivot.plot.bar(rot=10, figsize=(10, 4.5), color=["#bb7c43", "#3d7ea1"])
        ax.set(ylabel="Competition RMSE (yards)", xlabel="Role", title="Baseline error by player role")
        plt.tight_layout()
        save_figure(ax.figure, "09_baseline_rmse_by_role.png")
        plt.show()

    horizon_summary = (
        scoring.groupby("frame_id", sort=True)[["dist_last", "dist_cv"]]
        .agg(["mean", "count"])
    )
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.4))
    for name, column in [("Last position", "dist_last"), ("Constant velocity", "dist_cv")]:
        means = scoring.groupby("frame_id")[column].mean()
        axs[0].plot(means.index / FPS, means.values, marker=".", label=name)
    axs[0].set(xlabel="Seconds after release", ylabel="ADE at this frame (yards)",
               title="All scored players: error by horizon")
    axs[0].legend()
    for role in focus_roles:
        part = scoring[scoring["player_role"].eq(role)]
        means = part.groupby("frame_id")["dist_cv"].mean()
        if len(means):
            axs[1].plot(means.index / FPS, means.values, marker=".", label=role)
    axs[1].set(xlabel="Seconds after release", ylabel="Constant-velocity error (yards)",
               title="CV baseline: error growth by role")
    axs[1].legend()
    plt.tight_layout()
    save_figure(fig, "10_error_by_forecast_horizon.png")
    plt.show()

    receiver_scored = scoring.loc[scoring["player_role"].eq("Targeted Receiver")].merge(
        receiver_separation[PLAYER_KEYS + ["nearest_defender_yards"]],
        on=PLAYER_KEYS, how="left", validate="many_to_one"
    )
    bins = [-np.inf, 2.0, 5.0, 10.0, np.inf]
    labels = ["<2 yd", "2–5 yd", "5–10 yd", ">=10 yd"]
    receiver_scored["separation_bin"] = pd.cut(
        receiver_scored["nearest_defender_yards"], bins=bins, labels=labels, right=False
    )
    sep_rows = []
    for band, part in receiver_scored.groupby("separation_bin", observed=True):
        for _, metric in evaluate_subset(part).iterrows():
            sep_rows.append({"separation_bin": str(band), **metric.to_dict()})
    sep_metrics = pd.DataFrame(sep_rows)
    if sep_metrics.empty:
        print("No targeted receiver observations with eligible defenders in the selected weeks.")
    else:
        display(sep_metrics.round(3))
        pivot = sep_metrics.pivot(index="separation_bin", columns="baseline", values="ADE_yards")
        pivot = pivot.reindex(labels)
        ax = pivot.plot(kind="bar", rot=0, figsize=(10, 4.5), color=["#b87849", "#2f7c96"])
        ax.set(xlabel="Nearest defender at release", ylabel="ADE (yards)",
               title="Targeted receivers: baseline error versus proximity")
        plt.tight_layout()
        save_figure(ax.figure, "11_receiver_proximity_and_error.png")
        plt.show()

    N_BOOTSTRAPS = 500
    GAME_KEYS = ["week", "game_id"]
    game_sums = (
        scoring.groupby(GAME_KEYS, sort=False)
        .agg(n=("sqerr_last", "size"), last_sq=("sqerr_last", "sum"), cv_sq=("sqerr_cv", "sum"))
        .reset_index()
    )
    if len(game_sums) < 2:
        print("Bootstrap skipped: need observations from at least two games.")
    else:
        per_game = game_sums[["n", "last_sq", "cv_sq"]].to_numpy(dtype=float)
        sample_idx = rng.integers(0, len(per_game), size=(N_BOOTSTRAPS, len(per_game)))
        sampled = per_game[sample_idx].sum(axis=1)
        rmse_last = np.sqrt(sampled[:, 1] / (2 * sampled[:, 0]))
        rmse_cv = np.sqrt(sampled[:, 2] / (2 * sampled[:, 0]))
        delta = rmse_cv - rmse_last
        observed_delta = float(baseline_metrics.loc[baseline_metrics["baseline"].eq("Constant velocity"), "RMSE_yards"].iloc[0] -
                               baseline_metrics.loc[baseline_metrics["baseline"].eq("Last position"), "RMSE_yards"].iloc[0])
        ci_lo, ci_hi = np.quantile(delta, [.025, .975])
        print(f"Observed CV - last-position RMSE: {observed_delta:+.4f} yards")
        print(f"Paired game bootstrap 95% interval: [{ci_lo:+.4f}, {ci_hi:+.4f}] yards")
        print(f"Game clusters: {len(per_game):,}; bootstrap draws: {N_BOOTSTRAPS}")
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.hist(delta, bins=30, color="#627fab", edgecolor="white")
        ax.axvline(0, color="black", linestyle="--", label="Equal RMSE")
        ax.axvline(observed_delta, color="#b54c3f", label="Observed difference")
        ax.set(xlabel="CV RMSE − last-position RMSE (yards)", ylabel="Bootstrap draws",
               title="Paired game-level uncertainty (exploratory)")
        ax.legend()
        plt.tight_layout()
        save_figure(fig, "12_game_bootstrap_rmse_difference.png")
        plt.show()

    if SAVE_FIGURES:
        baseline_metrics.to_csv(FIG_DIR / "baseline_metrics.csv", index=False)
        role_metrics.to_csv(FIG_DIR / "role_metrics.csv", index=False)
        sequence_lengths.to_csv(FIG_DIR / "sequence_lengths.csv", index=False)
        receiver_separation.to_csv(FIG_DIR / "receiver_release_separation.csv", index=False)
        if not sep_metrics.empty:
            sep_metrics.to_csv(FIG_DIR / "separation_band_metrics.csv", index=False)

    print("EDA completed for weeks:", selected_weeks)
    print("Scored player sequences:", scoring[PLAYER_KEYS].drop_duplicates().shape[0])
    print("Scored future frames:", len(scoring))
    print("\nKey reference metrics (yards):")
    display(baseline_metrics.round(4))
    print("\nModeling priority: preserve strict time/weekly grouping and reuse these exact scoring definitions.")
    print("Output folder:", FIG_DIR.resolve() if SAVE_FIGURES else "Figure saving disabled")
    return receiver_separation
