# Task 6.22: scater's isOutlier flags on the test fixtures, the reference of
# tests/test_outlier_qc.py.
#
# What it does: reads, from the folder given as the only argument, each fixture's
# counts (<fixture>.mtx, cells x features), gene symbols (<fixture>_symbols.txt) and,
# when present, batches (<fixture>_batches.txt); computes scuttle's per-cell QC
# metrics (perCellQCMetrics with the MT- features as the Mito subset and percent.top 20)
# and flags them with isOutlier (scater re-exports scuttle's), one batch per sample
# when batches are given; writes <fixture>_flags.csv (one row per cell, NA kept) and
# <fixture>_thresholds.csv (case, group, lower, higher) and versions.csv.
#
# What it does not: run on its own. tests/fixtures/make_scater_reference.py writes
# its inputs and stores its outputs with their digests:
#   uv run --directory tests python -m fixtures.make_scater_reference

suppressPackageStartupMessages({
  library(Matrix)
  library(scuttle)
})

folder <- commandArgs(trailingOnly = TRUE)[1]

flag_fixture <- function(fixture) {
  counts <- t(as(readMM(file.path(folder, paste0(fixture, ".mtx"))), "CsparseMatrix"))
  symbols <- readLines(file.path(folder, paste0(fixture, "_symbols.txt")))
  batch_path <- file.path(folder, paste0(fixture, "_batches.txt"))
  batch <- if (file.exists(batch_path)) readLines(batch_path) else NULL
  metrics <- perCellQCMetrics(
    counts,
    subsets = list(Mito = startsWith(symbols, "MT-")),
    percent.top = 20
  )
  # Each case: the metric, then isOutlier's arguments (cytoplex's test names the same).
  cases <- list(
    log1p_total_counts = list(log1p(metrics$sum), 5, "both"),
    log1p_features_detected = list(log1p(metrics$detected), 5, "both"),
    percent_top_20 = list(metrics$percent.top_20, 5, "both"),
    percent_mito_higher = list(metrics$subsets_Mito_percent, 3, "higher"),
    total_counts_lower = list(metrics$sum, 3, "lower")
  )
  flags <- list()
  thresholds <- list()
  for (name in names(cases)) {
    case <- cases[[name]]
    flagged <- isOutlier(case[[1]], nmads = case[[2]], type = case[[3]], batch = batch)
    flags[[name]] <- as.logical(flagged)
    limits <- attr(flagged, "thresholds")
    if (is.null(dim(limits))) {
      limits <- matrix(limits, ncol = 1, dimnames = list(names(limits), ""))
    }
    # Every digit, so the stored limits are R's doubles exactly.
    thresholds[[name]] <- data.frame(
      case = name,
      group = colnames(limits),
      lower = sprintf("%.17g", limits["lower", ]),
      higher = sprintf("%.17g", limits["higher", ])
    )
  }
  write.csv(as.data.frame(flags), file.path(folder, paste0(fixture, "_flags.csv")),
            row.names = FALSE)
  write.csv(do.call(rbind, thresholds),
            file.path(folder, paste0(fixture, "_thresholds.csv")), row.names = FALSE)
}

for (fixture in c("pbmc3k", "synthetic")) {
  flag_fixture(fixture)
}
write.csv(
  data.frame(
    package = c("R", "scuttle"),
    version = c(paste(R.version$major, R.version$minor, sep = "."),
                as.character(packageVersion("scuttle")))
  ),
  file.path(folder, "versions.csv"),
  row.names = FALSE
)
