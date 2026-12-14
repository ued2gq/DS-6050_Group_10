import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, DataLoader
from .config import BATCH_SIZE, SEED

class NFLPlayerDataset(Dataset):

    def __init__(self, records):
        self.records = records

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        return self.records[idx]


def collate_trajectories(samples):

    return {
        "history": pad_sequence(
            [torch.from_numpy(r["history"]) for r in samples],
            batch_first=True
        ),

        "history_lengths": torch.tensor(
            [len(r["history"]) for r in samples],
            dtype=torch.long
        ),

        "static": torch.tensor(
            np.stack([r["static"] for r in samples]),
            dtype=torch.float32
        ),

        "velocity": torch.tensor(
            np.stack([r["velocity"] for r in samples]),
            dtype=torch.float32
        ),

        "target": pad_sequence(
            [torch.from_numpy(r["target"]) for r in samples],
            batch_first=True
        ),

        "mask": pad_sequence(
            [torch.from_numpy(r["target_mask"]) for r in samples],
            batch_first=True,
            padding_value=False
        ),

        "horizon": torch.tensor(
            [r["horizon"] for r in samples],
            dtype=torch.long
        ),

        "metadata": [
            {
                k: r[k]
                for k in ["week", "game_id", "play_id", "nfl_id", "role"]
            }
            for r in samples
        ]
    }

def make_loaders(train_records, val_records, test_records):
    train_loader = DataLoader(
        NFLPlayerDataset(train_records),
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collate_trajectories
    )

    val_loader = DataLoader(
        NFLPlayerDataset(val_records),
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_trajectories
    )

    test_loader = DataLoader(
        NFLPlayerDataset(test_records),
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_trajectories
    )

    sample_batch = next(iter(train_loader))

    print("History shape:", sample_batch["history"].shape)
    print("Future shape:", sample_batch["target"].shape)
    print("Valid future frames:", sample_batch["mask"].sum().item())
    return train_loader, val_loader, test_loader, sample_batch

def collate_context(samples):
    batch = collate_trajectories(samples)
    batch['neighbors'] = torch.from_numpy(np.stack([r['neighbors'] for r in samples]))
    batch['neighbor_lengths'] = torch.from_numpy(np.stack([r['neighbor_lengths'] for r in samples]))
    return batch

def context_loader(records, shuffle=False):
    return DataLoader(NFLPlayerDataset(records), batch_size=BATCH_SIZE,
                      shuffle=shuffle, collate_fn=collate_context,
                      generator=torch.Generator().manual_seed(SEED))
