# Issue #95: what the R packages dsb and SoupX compute on a real sample with its empty
# droplets, the reference of tests/test_real_samples.py.
#
# What it does: reads the inputs from the folder given as the only argument and writes
# one CSV file per result there, every number with 17 digits (R's doubles exactly), and
# versions.csv.
#
# What it does not: run on its own. tests/fixtures/make_droplet_references.py writes the
# inputs and stores the results with their digests:
#   uv run --directory tests python -m fixtures.make_droplet_references

suppressPackageStartupMessages(library(Matrix))

folder <- commandArgs(trailingOnly = TRUE)[1]
input <- function(name) file.path(folder, name)

save <- function(values, name) {
  values <- as.matrix(values)
  text <- matrix(sprintf("%.17g", values), nrow(values))
  write.table(text, input(paste0("out_", name, ".csv")),
              sep = ",", quote = FALSE, row.names = FALSE, col.names = FALSE)
}

# --- dsb: proteins are rows in R ------------------------------------------------------

read_proteins <- function(name) {
  values <- t(as.matrix(read.csv(input(name), header = FALSE)))
  dimnames(values) <- list(readLines(input("proteins.txt")), paste0("c", seq_len(ncol(values))))
  values
}
cells <- read_proteins("cells.csv")
empty <- read_proteins("empty.csv")
save(t(dsb::DSBNormalizeProtein(cells, empty, denoise.counts = TRUE,
                                use.isotype.control = FALSE)), "dsb_denoise")
save(t(dsb::DSBNormalizeProtein(cells, empty, denoise.counts = TRUE,
                                use.isotype.control = TRUE,
                                isotype.control.name.vec = readLines(input("controls.txt")))),
     "dsb_controls")

# --- SoupX ---------------------------------------------------------------------------

counts <- t(as(readMM(input("genes.mtx")), "CsparseMatrix"))
dimnames(counts) <- list(paste0("g", seq_len(nrow(counts))), paste0("c", seq_len(ncol(counts))))
soup <- scan(input("soup.csv"), quiet = TRUE)
channel <- SoupX::SoupChannel(counts, counts, calcSoupProfile = FALSE)
channel <- SoupX::setSoupProfile(
  channel, data.frame(row.names = rownames(counts), est = soup / sum(soup), counts = soup)
)
channel <- SoupX::setClusters(channel, setNames(readLines(input("groups.txt")), colnames(counts)))
channel <- SoupX::autoEstCont(channel, doPlot = FALSE, verbose = FALSE)
corrected <- SoupX::adjustCounts(channel, verbose = 0)
save(channel$fit$rhoEst, "soupx_contamination")
save(colSums(corrected), "soupx_cells")
save(rowSums(corrected), "soupx_features")

packages <- c("dsb", "mclust", "limma", "SoupX")
write.csv(
  data.frame(
    package = c("R", packages),
    version = c(paste(R.version$major, R.version$minor, sep = "."),
                vapply(packages, \(p) as.character(packageVersion(p)), ""))
  ),
  input("versions.csv"),
  row.names = FALSE
)
