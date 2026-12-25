# Training on shuffled batches

A model trained by stochastic gradient descent wants its cells in random batches, over and
over. `Matrix.to_shuffled_batches()` gives them from a store that need not fit in memory.

## The loop

Do the steps before training once, and keep their result with `collect()`. Otherwise the whole plan
runs again for every epoch.

```python
import cytoplex as cp
import numpy as np

atlas = cp.scan("atlas.cpx").with_default_layer("counts")
atlas = atlas.normalize_total(1e4).log1p()
atlas = atlas.highly_variable_genes(n_top_genes=20)
atlas = atlas.filter(cp.feature_column("highly_variable")).collect()

matrix = atlas.layer("log1p")
labels = atlas.pull(cp.cell_column("cell_type")).to_physical().to_numpy()
```

Each item is a batch and the numbers of its rows, which find the labels:

```python
for epoch in range(2):
    for batch, rows in matrix.to_shuffled_batches(n_cells=1024, seed=0, epoch=epoch):
        x = batch.toarray()  # 1024 cells x 20 genes, float32
        y = labels[rows]
```

Every cell comes exactly once per epoch. The same arguments give the same batches,
whatever the number of threads or the `memory_limit`. The last batch may be smaller.

## How well the cells are mixed

A store is read in blocks of 4,096 cells. The blocks come in random order, and each cell is drawn from
`mix_blocks` blocks' worth of cells held in memory, 16 by default. If the store has no more blocks
than that, the batches are truly random. If it has more, cells stored next to each other stay
together to a degree, which matters when the cells lie sample after sample.

The table has a store of 200,000 cells (49 blocks), 20 samples of the same size stored one after another, in
batches of 1,024. The distance is the part of a batch that would have to change sample to match
the store's shares: 0 is a perfect match.

| `mix_blocks` | Samples in a batch | Distance, mean | Distance, worst batch |
| --- | --- | --- | --- |
| 1 | 1.5 | 0.92 | 0.95 |
| 4 | 14.9 | 0.55 | 0.77 |
| 8 | 17.8 | 0.38 | 0.57 |
| 16 (default) | 19.0 | 0.21 | 0.37 |
| 32 | 20.0 | 0.09 | 0.20 |
| 49, every block | 20.0 | 0.05 | 0.09 |
| Random cells | 20.0 | 0.05 | 0.08 |
| Stored order | 1.1 | 0.95 | 0.95 |

Raise `mix_blocks` as far as memory allows if the cells are sorted by sample or by type. The memory held is up to 1.5
times that many blocks of the layer and a few blocks more, so selecting the genes first makes room
for a larger number.

## In PyTorch

cytoplex does not depend on PyTorch. This data set is all it takes:

```python
import torch


class ShuffledCells(torch.utils.data.IterableDataset):
    """Batches of (values, labels), in another order each epoch."""

    def __init__(self, matrix, labels, n_cells, seed):
        self.matrix, self.labels = matrix, torch.as_tensor(np.array(labels))
        self.n_cells, self.seed, self.epoch = n_cells, seed, 0

    def __iter__(self):
        batches = self.matrix.to_shuffled_batches(
            n_cells=self.n_cells, seed=self.seed, epoch=self.epoch
        )
        self.epoch += 1
        for batch, rows in batches:
            yield torch.from_numpy(batch.toarray()), self.labels[rows]


cells = ShuffledCells(matrix, labels, n_cells=1024, seed=0)
for x, y in torch.utils.data.DataLoader(cells, batch_size=None):
    pass  # one training step
```

`batch_size=None` tells the `DataLoader` that the items are batches already. Leave `num_workers`
at 0: every worker would give all the cells.
