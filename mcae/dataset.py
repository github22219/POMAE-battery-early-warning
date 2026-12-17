"""序列数据集类。"""

from typing import List

import numpy as np
import torch
from torch.utils.data import Dataset

from .data_utils import FileData


class SeqDataset(Dataset):
    """将 FileData 列表转换为 (x0, x1, t) 滑动窗口序列。"""

    def __init__(
        self,
        files: List[FileData],
        seq_len: int,
        stride: int,
        preload_tensors: bool = False,
        include_file_baseline: bool = False,
        include_ecm_temperature: bool = False,
    ):
        self.files = list(files)
        self.samples = []
        self.sample_file_indices = []
        self.file_names = [f.name for f in files]
        for file_index, f in enumerate(files):
            n = len(f.x0)
            for i in range(0, max(0, n - seq_len + 1), stride):
                x0 = f.x0[i : i + seq_len]
                x1 = f.x1[i : i + seq_len]
                t = f.time[i : i + seq_len]
                extras = []
                if include_file_baseline:
                    baseline = f.x0_baseline
                    if baseline is None:
                        baseline = np.zeros((x0.shape[-1],), dtype=np.float32)
                    extras.append(np.asarray(baseline, dtype=np.float32))
                if include_ecm_temperature:
                    if f.ecm_temperature is None:
                        temperature = np.full((seq_len,), 25.0, dtype=np.float32)
                    else:
                        temperature = np.asarray(
                            f.ecm_temperature[i : i + seq_len], dtype=np.float32
                        )
                    extras.append(temperature)
                self.samples.append((x0, x1, t, *extras))
                self.sample_file_indices.append(file_index)

        self._preloaded = False
        if preload_tensors and len(self.samples) > 0:
            new_samples = []
            for sample in self.samples:
                x0, x1, t = sample[:3]
                tensors = [
                    torch.from_numpy(np.ascontiguousarray(x0)).float(),
                    torch.from_numpy(np.ascontiguousarray(x1)).float(),
                    torch.from_numpy(np.ascontiguousarray(t)).float(),
                ]
                for extra in sample[3:]:
                    tensors.append(torch.from_numpy(np.ascontiguousarray(extra)).float())
                new_samples.append(tuple(tensors))
            self.samples = new_samples
            self._preloaded = True

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        sample = self.samples[idx]
        if self._preloaded:
            return sample
        tensors = tuple(torch.from_numpy(value) for value in sample)
        return tensors
