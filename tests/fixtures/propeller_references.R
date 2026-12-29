# Issue #93: what limma computes for the shares of cell types between conditions, the
# reference of tests/test_differential_abundance.py.
#
# What it does: reads, from the folder given as the only argument, a table of counts (samples
# are rows, groups columns) and one of samples (condition, covariates) per case, and writes one
# CSV file per result there, every number with 17 digits, and versions.csv.
#
# speckle was not installed, so this is not its code: the transforms and the two tests are
# written out from the method (Phipson et al. 2022, "propeller: testing for differences in
# cell type proportions in single cell data") on limma's own lmFit, contrasts.fit and eBayes,
# which speckle's propeller calls too.
#
# What it does not: run on its own. tests/fixtures/make_propeller_references.py writes the
# inputs and stores the results with their digests:
#   uv run --directory tests python -m fixtures.make_propeller_references

suppressPackageStartupMessages(library(limma))

folder <- commandArgs(trailingOnly = TRUE)[1]
input <- function(name) file.path(folder, name)

save <- function(values, name) {
  values <- as.matrix(values)
  text <- matrix(sprintf("%.17g", values), nrow(values))
  write.table(text, input(paste0("out_", name, ".csv")),
              sep = ",", quote = FALSE, row.names = FALSE, col.names = FALSE)
}

for (case in readLines(input("cases.txt"))) {
  counts <- as.matrix(read.csv(input(paste0(case, "_counts.csv")), header = FALSE))
  samples <- read.csv(input(paste0(case, "_samples.csv")), stringsAsFactors = TRUE)
  shares <- counts / rowSums(counts)
  padded <- (counts + 0.5) / rowSums(counts + 0.5)
  values <- list(logit = log(padded / (1 - padded)), arcsine = asin(sqrt(shares)))
  # One column per condition, so that a contrast compares two of them.
  formula <- if (ncol(samples) > 1) ~ 0 + condition + covariate else ~ 0 + condition
  design <- model.matrix(formula, samples)
  n_conditions <- nlevels(samples$condition)
  means <- apply(shares, 2, \(share) tapply(share, samples$condition, mean))
  for (transform in names(values)) {
    for (robust in c(FALSE, TRUE)) {
      name <- paste(case, transform, if (robust) "robust" else "plain", sep = "_")
      # The second condition against the first.
      contrast <- c(-1, 1, rep(0, ncol(design) - 2))
      fit <- lmFit(t(values[[transform]]), design)
      fit <- eBayes(contrasts.fit(fit, contrast), robust = robust)
      save(cbind(colSums(counts) / sum(counts), means[2, ], means[1, ],
                 means[2, ] / means[1, ], fit$t[, 1], fit$p.value[, 1],
                 p.adjust(fit$p.value[, 1], method = "BH")),
           paste0(name, "_two"))
      if (n_conditions == 2) next
      # All conditions: the coefficients beside the intercept's, together.
      with_intercept <- design
      with_intercept[, 1] <- 1
      fit <- lmFit(t(values[[transform]]), with_intercept)
      fit <- eBayes(fit[, 2:n_conditions], robust = robust)
      save(cbind(fit$F, fit$F.p.value, p.adjust(fit$F.p.value, method = "BH")),
           paste0(name, "_all"))
    }
  }
}

packages <- c("limma", "statmod")
write.csv(
  data.frame(
    package = c("R", packages),
    version = c(paste(R.version$major, R.version$minor, sep = "."),
                vapply(packages, \(p) as.character(packageVersion(p)), ""))
  ),
  input("versions.csv"),
  row.names = FALSE
)
