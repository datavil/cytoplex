# Weighted nearest neighbours: check a formula apart from the approximate search (#62)

**Works:**
- Seurat's `FindMultiModalNeighbors` finds neighbours with Annoy. On 400 real cells a weight differed by up to
  0.99 from the same formulas with exact neighbours. Run R a second time with Annoy's `search.k` raised until
  it is exhaustive (`tests/fixtures/r_references.R` replaces `AnnoyNN`): then weights agree to 3e-7 and the
  neighbours and `wsnn` are the same. Store both runs: the exhaustive one tests the formula, the default
  one says what a user will see.
- The same for muon: its formula, searched exactly, correlates 0.994 with Seurat's weights; muon itself
  0.49, as NN-descent on its Jaccard metric misses most of the cells the bandwidth needs.
- Rank by `1 - similarity`, summed with `expm1`: beside a 1, small differences are lost and ties appear.

**Breaks:**
- A shared-neighbour graph can hold every pair of cells. A few rows of zeros are enough: scaled to length 1,
  other rows are far from each other in many dimensions and all are nearer to the zeros. Count the edges
  before filling the graph, and refuse above a bound, but never on small data.
- Seurat divides by a bandwidth of 0 when all of a cell's far neighbours are at its nearest distance.
