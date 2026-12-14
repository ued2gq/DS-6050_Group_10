from pathlib import Path
import random

import numpy as np
import torch

SEED = 55
FPS = 10
HISTORY_STEPS = 30
BATCH_SIZE = 128
MAX_EPOCHS = 35
PATIENCE = 7
LR = 0.001
HID_DIM = 128
N_LAYERS = 2
DROPOUT = 0.20
TEACHER_FORCING_RATIO = 0.50
CLIP = 1.0
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TRAIN_WEEKS = list(range(1, 13))
VAL_WEEKS = list(range(13, 16))
TEST_WEEKS = list(range(16, 19))
PLAYER_KEYS = ["week", "game_id", "play_id", "nfl_id"]
PLAY_KEYS = ["week", "game_id", "play_id"]
FRAME_KEYS = PLAYER_KEYS + ["frame_id"]
GAME_KEYS = ["week", "game_id"]
HIST_FEATURES = ["dx_rel", "dy_rel", "speed", "accel", "sin_dir", "cos_dir",
                 "sin_orientation", "cos_orientation", "vx", "vy"]
STATIC_FEATURES = ["ball_dx", "ball_dy", "horizon", "is_receiver", "is_defender"]
INPUT_DIM = len(HIST_FEATURES)
STATIC_DIM = len(STATIC_FEATURES)
K_NEIGHBORS = 5
NEIGHBOR_DIM = INPUT_DIM + 3
N_HEADS = 4
D_LATENT = 64

def reset_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
