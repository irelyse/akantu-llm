import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


class PackedDataset(Dataset):
    """Isoma token ids muri .bin (uint16) igakata mu bloks z'uburebure bw'ukuri."""

    def __init__(self, bin_path: str, block_size: int):
        self.data = np.memmap(bin_path, dtype=np.uint16, mode="r")
        self.block_size = block_size
        self.n = (len(self.data) - 1) // block_size
        if self.n <= 0:
            raise ValueError(f"{bin_path} ni nto cyane kuri block_size={block_size}")

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i: int):
        s = i * self.block_size
        chunk = torch.from_numpy(self.data[s:s + self.block_size + 1].astype(np.int64))
        return chunk[:-1], chunk[1:]  # (input, target) yimuwe kimwe


def make_loader(bin_path: str, block_size: int, batch_size: int,
                shuffle: bool = True, num_workers: int = 0) -> DataLoader:
    return DataLoader(PackedDataset(bin_path, block_size), batch_size=batch_size,
                      shuffle=shuffle, num_workers=num_workers, drop_last=True)
