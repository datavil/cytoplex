# Clustering and UMAP from a sample: a proposal

Status: decisions 1 to 5 were accepted by the user on Dec 30, 2026. Nothing is built. The work is
tracked in [#114](https://github.com/datavil/cytoplex/issues/114).

**In short:** above about 1M cells, the graph, Leiden and UMAP are what stops cytoplex from
scaling. A sample of the cells can be clustered and laid out exactly, and every other cell then
takes the label of its nearest sampled cells. `sample` and `transfer_labels` already do this for
labels. What is missing is the UMAP, a run that streams, and a warning for cells the sample does not
represent. Exact stays the default, and no step samples unless asked.

## 1. Decisions

| # | Question | Recommendation | Why |
| --- | --- | --- | --- |
| 1 | How do the other cells get a label and a position (§4)? | **Nearest sampled cells**, not a neural network | The search exists, is exact and bit-identical (R11), and needs no PyTorch |
| 2 | Where does it go in the API (§5)? | **Extend `transfer_labels`**, no new step | The two-plan route works today and shows the user that a sample was used |
| 3 | What size of sample does the guide advise (§6)? | **200,000, always written by the user** | A default would hide the choice that decides which rare types survive |
| 4 | Is a cell unlike the sample flagged (§6)? | **Yes, by its distance** to its nearest sampled cells | The confidence of today does not show a missing cell type (§3) |
| 5 | When is it built? | **After the work already planned**, step 1 (docs) any time | The project's own benchmarks stop at 1M cells |

Any new argument or column name needs the user's approval before it is built.

## 2. Why

At 1M synthetic cells the workflow takes 4 min 15 s and 4.8 GB (README, a 16 GB M4), and at 1.25M
real ones 3 to 4 min and 8 GB (a 24 GB M4 Pro). QC, normalization, variable genes and
PCA stream, so their time grows with the cells and their memory hardly does. The graph steps hold
every cell in memory, and exact neighbour search compares all pairs of cells.

[scAtlasPy](https://github.com/scAtlasPy/scAtlasPy) 1.0.0 avoids this by sampling. It runs Louvain
and UMAP on at most 200,000 cells (`fit_sample_n`), trains one small network to predict the
cluster and one to predict the position, and applies them to all cells. Its
[preprint](https://www.biorxiv.org/content/10.64898/2026.09.03.748766v1.full), not peer reviewed,
reports 100M cells in 7.68 hours with a 42.86 GB peak on a 64 GB laptop, and an NMI of 0.888 against
scanpy's clusters on the Human Lung Cell Atlas core.

## 3. What was measured

Dec 30, 2026, cytoplex 0.6.0, on an Apple M4 Pro with 24 GB. Single runs.

**The route works today.** On the synthetic 100k cells, PCA ran on all cells, 20,000 of them were
sampled, clustered and laid out, and `transfer_labels` labelled all 100k:

| Step | Time |
| --- | --- |
| Normalize, variable genes and PCA (no QC), all cells | 1.67 s |
| Neighbours, Leiden and UMAP, 20,000 cells | 2.16 s |
| Labels for all 100k cells | 0.65 s |

The labels equal those of clustering every cell (ARI 1.0). That says little about accuracy: this data
has 8 well separated clusters.

**On real data the sample size decides.** 16,382 pancreas cells of several technologies, not
batch-corrected, one PCA over all cells. The sample was clustered at resolution 1 and labels were
spread by a majority of 15 neighbours in that PCA (scikit-learn's search, not `transfer_labels`).
Three samples of each size:

| Sampled cells | Clusters | ARI against clustering every cell | Macrophages (79 cells) own a cluster |
| --- | --- | --- | --- |
| all | 30 or 31 | 0.996 to 0.998 (other seeds) | yes |
| 8,000 | 29 or 30 | 0.961 to 0.969 | 3 of 3 |
| 4,000 | 24 to 27 | 0.881 to 0.920 | 3 of 3 |
| 2,000 | 23 | 0.822 to 0.830 | 2 of 3 |
| 1,000 | 16 to 19 | 0.711 to 0.757 | 0 of 3 |

- A smaller sample gives fewer, coarser clusters at the same resolution. Part of the lower ARI is this
  and not wrong labels; the two were not separated.
- **Confidence does not warn.** At every size at most 2% of the cells had fewer than 8 of 15 neighbours
  agreeing, also where macrophages had lost their cluster. The neighbours of a missing type agree on
  the wrong label.
- Five rarer or closely related types own no cluster even when every cell is clustered, so this data
  cannot say how sampling treats them.

**At 1.25M real cells** ([performance.md](../performance.md), [#113](https://github.com/datavil/cytoplex/issues/113)), labels from samples of
50,000 to 200,000 take 38 to 62 s with the import, against 181 s (approximate neighbours) or about 240 s
(exact) for every cell, with the faster `leiden` of #115. They agree with full
clusterings nearly as well as those agree with each other (mean ARI 0.59 to 0.65, against 0.60 to 0.69), but
they are worse:

- modularity is 0.770 to 0.792, against 0.801 to 0.814;
- conventional dendritic cells (4,570) own a cluster in 3 of 4 full runs and in 1 of 9 samples;
- small, distinct types keep theirs: plasmablasts always, platelets in 8 of 9.

So a sample can lose a type that is not even among the rarest, and in this range its size mattered little. Whether a higher resolution on the sample brings the detail back is not known.

## 4. How the other cells get their label and position

| Option | For | Against |
| --- | --- | --- |
| **Nearest sampled cells** (recommended) | Built (`neighbors_between.rs`), exact, bit-identical on any thread count, no training, gives a distance | Work grows with cells × sample |
| A small neural network (scAtlasPy) | Cost per cell does not depend on the sample | A PyTorch dependency, training, results that vary by device (against R11), and a label for any cell however strange |
| Nearest cluster centre | Cheapest | Wrong for clusters that are not round |

- **Label:** the most frequent among the `n_neighbors` nearest sampled cells, as `transfer_labels` does.
- **Position:** the mean of those cells' UMAP positions, weighted by closeness. umap-learn starts
  new points this way; its further optimisation is left out. Sampled cells keep their own position. A
  cell between two clusters lands between them, so the docs must say that such bridges can be artefacts.

**Cost, extrapolated and not measured.** Exact search took 84 s for 1M × 1M cells, about 1.2e10 pairs a
second. At that rate, 200,000 sampled cells take about 3 min against 10M cells and 28 min against 100M.

**Memory.** `transfer_bytes` counts about 760 bytes a cell at 50 components and 15 neighbours: 7.6 GB at
10M cells, 76 GB at 100M. The labels alone need a few bytes a cell, and each cell is computed on its own,
so this can stream by blocks. The sample itself takes about 0.2 GB.

## 5. What it looks like

Today, for labels:

```python
atlas = cp.scan("atlas_pca.cpx")  # with X_pca and its loadings, computed on every cell

(
    atlas.sample(200_000, seed=0)
    .neighbors("X_pca")
    .leiden(seed=0)
    .umap(seed=0)
    .sink_zarr("sampled.cpx")
)

atlas.transfer_labels(
    "sampled.cpx", "leiden", layer="log1p", embedding_into="X_pca_sampled"
).sink_zarr("labelled.cpx")
```

It has three gaps:

1. **No UMAP** for the cells outside the sample.
2. **All coordinates are held in memory**, and are computed again though `X_pca` is stored.
3. **No distance**, so a cell unlike the sample goes unnoticed.

Recommended: arguments on `transfer_labels` that name the reference embeddings to carry over, the
stored embedding to use instead of projecting, and a column for the distance. The names are open.

The alternative is one argument on `neighbors`, such as a number of sampled cells. It is shorter, but
the graph would then cover only some cells, and every step that reads a graph would have to know. It
would also be easy to miss in a plan that results are approximate.

## 6. Rare cells

A random 200,000 cells hold very little of a rare type in a large atlas. Expected number sampled:

| Cells of the type | In 1M cells | In 10M | In 100M |
| --- | --- | --- | --- |
| 100 | 20 | 2 | 0.2 |
| 1,000 | 200 | 20 | 2 |
| 10,000 | 2,000 | 200 | 20 |

A type with fewer sampled cells than `n_neighbors` can hardly form a cluster. So:

- **Sample by group when there is one.** `sample(5_000, by="tissue", seed=0)` keeps small tissues; it
  works today.
- **Flag distant cells** (decision 4). The user can sample again among the flagged cells and cluster
  those. How well distance finds a missing type is not measured; the first check of step 2 must show it.
- **Say so in the docs:** use exact clustering to look for rare types.

Sampling that favours sparse regions (geometric sketching) may do better. It is left out until the
distance flag has been tried.

## 7. Steps

Each is one commit with its tests and docs, and has its own issue.

1. **How-to: "Cluster a very large atlas"** ([#109](https://github.com/datavil/cytoplex/issues/109)). The code of §5 with the warnings of §6. No API
   change.
2. **Distance column** in `transfer_labels` ([#110](https://github.com/datavil/cytoplex/issues/110)). Test: remove one cell type from the sample and
   check that its cells are flagged. If they are not, stop and reconsider decision 4.
3. **UMAP positions** carried over with the labels ([#111](https://github.com/datavil/cytoplex/issues/111)).
4. **Streaming** ([#112](https://github.com/datavil/cytoplex/issues/112)): use the stored embedding, hold blocks and not all cells, and correct
   `estimate`. Target: peak memory at 1M cells within 10% of that at 200k.
5. **Benchmark on real data with 1M cells** ([#113](https://github.com/datavil/cytoplex/issues/113)), asked for by the user on Dec 30, 2026. It can
   run before steps 2 to 4 for the labels.

## 8. What is not known

- Whether a higher resolution, or a sample of more than 200,000 cells, keeps similar types apart (§3).
- Whether `sample` and PCA stay within memory at 10M cells or more. Neither was run above 1M.
- Graph indices are `uint32`, which allows 4.29 billion cells, so this is not a limit here.
- Batch correction: `harmony_integrate` holds every cell too. Whether it can be fitted on a sample was
  not looked at. Clustering an uncorrected atlas mostly finds batches.
