import numpy as np
import pyarrow.parquet as pq
import torch
from torch.utils.data import IterableDataset, get_worker_info


class ParquetBatches(IterableDataset):
    def __init__(self, path, metadata, batch_size=1024, shuffle_seed=None):
        self.path = path
        self.numeric = metadata["numeric_features"]
        self.categorical = metadata["categorical_features"]
        self.label = metadata["label_column"]
        self.batch_size = batch_size
        self.shuffle_seed = shuffle_seed

    def __iter__(self):
        parquet = pq.ParquetFile(self.path)
        groups = np.arange(parquet.num_row_groups)

        rng = None
        if self.shuffle_seed is not None:
            rng = np.random.default_rng(self.shuffle_seed)
            rng.shuffle(groups)

        worker = get_worker_info()
        if worker is not None:
            groups = groups[worker.id::worker.num_workers]

        columns = [*self.numeric, *self.categorical, self.label]

        for group in groups:
            table = parquet.read_row_group(int(group), columns=columns)
            dense = np.column_stack([table[name].to_numpy() for name in self.numeric])
            cats = np.column_stack([table[name].to_numpy() for name in self.categorical])
            labels = table[self.label].to_numpy().astype(np.float32)

            rows = np.arange(len(labels))
            if rng is not None:
                rng.shuffle(rows)

            for start in range(0, len(rows), self.batch_size):
                batch = rows[start:start + self.batch_size]
                yield (
                    torch.from_numpy(dense[batch]),
                    torch.from_numpy(cats[batch]),
                    torch.from_numpy(labels[batch]),
                )
