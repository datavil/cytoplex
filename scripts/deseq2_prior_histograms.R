# Write crates/cytoplex-algo/src/deseq2_prior_histograms.txt: the simulated histograms
# that DESeq2 matches the spread of its dispersions to when a design leaves 1 to 3
# residual degrees of freedom (issue 65; estimateDispersionsPriorVar in R/core.R of
# DESeq2 1.54.2). DESeq2 draws them after set.seed(2), so they never change: they depend on
# the degrees of freedom only, not on the data. Base R only, DESeq2 is not needed. The
# file in the repository was written by R 4.5.2.
#
# Usage: Rscript --vanilla scripts/deseq2_prior_histograms.R
#
# One line per histogram: the degrees of freedom, the index of the prior variance in
# seq(0, 8, length = 200) and of the first bin that is not empty (both from 0), then the
# counts from that bin to the last one that is not empty.
breaks <- -20:20 / 2
variances <- seq(from = 0, to = 8, length = 200)
lines <- character()
for (degrees in 1:3) {
  set.seed(2)
  for (index in seq_along(variances)) {
    draws <- log(rchisq(1e4, df = degrees)) +
      rnorm(1e4, 0, sqrt(variances[index])) - log(degrees)
    draws <- draws[draws > min(breaks) & draws < max(breaks)]
    counts <- hist(draws, breaks = breaks, plot = FALSE)$counts
    filled <- range(which(counts > 0))
    lines <- c(lines, paste(c(degrees, index - 1, filled[1] - 1,
                              counts[filled[1]:filled[2]]), collapse = " "))
  }
}
writeLines(lines, "crates/cytoplex-algo/src/deseq2_prior_histograms.txt")
