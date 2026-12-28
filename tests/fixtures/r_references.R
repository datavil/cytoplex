# Issues #95 and #62: what the R packages dsb, DESeq2, SoupX, Seurat and fgsea compute, the
# reference of tests/test_r_references.py.
#
# What it does: reads the inputs from the folder given as the only argument and writes
# one CSV file per result there, every number with 17 digits (R's doubles exactly), and
# versions.csv.
#
# What it does not: run on its own. tests/fixtures/make_r_references.py writes the
# inputs and stores the results with their digests:
#   uv run --directory tests python -m fixtures.make_r_references

suppressPackageStartupMessages({
  library(Matrix)
  library(DESeq2)
})

folder <- commandArgs(trailingOnly = TRUE)[1]
input <- function(name) file.path(folder, name)

# A matrix without names, as stored by numpy.savetxt.
read_matrix <- function(name) {
  values <- as.matrix(read.csv(input(name), header = FALSE))
  dimnames(values) <- NULL
  values
}

save <- function(values, name) {
  values <- as.matrix(values)
  text <- matrix(sprintf("%.17g", values), nrow(values))
  write.table(text, input(paste0("out_", name, ".csv")),
              sep = ",", quote = FALSE, row.names = FALSE, col.names = FALSE)
}

# --- dsb: proteins are rows in R ------------------------------------------------------

for (data in c("simulated", "real")) {
  cells <- t(read_matrix(paste0("dsb_", data, "_cells.csv")))
  empty <- t(read_matrix(paste0("dsb_", data, "_empty.csv")))
  rownames(cells) <- rownames(empty) <- paste0("protein", seq_len(nrow(cells)) - 1)
  colnames(cells) <- paste0("cell", seq_len(ncol(cells)))
  colnames(empty) <- paste0("droplet", seq_len(ncol(empty)))
  controls <- readLines(input(paste0("dsb_", data, "_controls.txt")))
  run <- function(...) {
    t(dsb::DSBNormalizeProtein(cell_protein_matrix = cells, empty_drop_matrix = empty, ...))
  }
  save(run(denoise.counts = FALSE), paste0("dsb_", data, "_background"))
  save(run(denoise.counts = TRUE, use.isotype.control = FALSE),
       paste0("dsb_", data, "_denoise"))
  save(run(denoise.counts = TRUE, use.isotype.control = TRUE,
           isotype.control.name.vec = controls),
       paste0("dsb_", data, "_controls"))
}

# --- Seurat's centred log-ratio: margin 1 is each feature, 2 each cell -----------------

counts <- t(read_matrix("clr_counts.csv"))
dimnames(counts) <- list(paste0("p", seq_len(nrow(counts))), paste0("c", seq_len(ncol(counts))))
for (margin in 1:2) {
  values <- Seurat::NormalizeData(as(counts, "CsparseMatrix"),
                                  normalization.method = "CLR", margin = margin,
                                  verbose = FALSE)
  save(t(as.matrix(values)), paste0("clr_", c("feature", "cell")[margin]))
}

# --- Weighted nearest neighbours: two embeddings of the same cells ----------------------

# Seurat searches neighbours with Annoy, which misses some. "exact" is the same function
# with a search that looks at every cell; "default" is Seurat as it comes.
annoy <- Seurat:::AnnoyNN
exhaustive <- annoy
formals(exhaustive)$search.k <- 1e6
for (data in c("simulated", "real")) {
  embeddings <- lapply(c(rna = "rna", protein = "protein"), \(modality) {
    values <- read_matrix(paste0("wnn_", data, "_", modality, ".csv"))
    dimnames(values) <- list(paste0("c", seq_len(nrow(values))),
                             paste0(modality, "PC_", seq_len(ncol(values))))
    values
  })
  cells <- rownames(embeddings$rna)
  counts <- matrix(1, 2, length(cells), dimnames = list(c("g1", "g2"), cells))
  object <- SeuratObject::CreateSeuratObject(as(counts, "CsparseMatrix"), assay = "rna")
  object[["protein"]] <- SeuratObject::CreateAssayObject(as(counts, "CsparseMatrix"))
  for (modality in names(embeddings)) {
    object[[paste0(modality, "_pca")]] <- SeuratObject::CreateDimReducObject(
      embeddings[[modality]], key = paste0(modality, "PC_"), assay = modality
    )
  }
  for (search in c("exact", "default")) {
    assignInNamespace("AnnoyNN", if (search == "exact") exhaustive else annoy, "Seurat")
    result <- Seurat::FindMultiModalNeighbors(
      object, reduction.list = list("rna_pca", "protein_pca"),
      dims.list = lapply(unname(embeddings), \(values) seq_len(ncol(values))),
      verbose = FALSE
    )
    name <- paste("wnn", data, search, sep = "_")
    save(cbind(result$rna.weight, result$protein.weight), paste0(name, "_weights"))
    found <- result[["weighted.nn"]]
    save(SeuratObject::Indices(found) - 1, paste0(name, "_neighbors"))
    if (search == "default") next
    save(SeuratObject::Distances(found), paste0(name, "_distances"))
    shared <- summary(as(result[["wsnn"]], "CsparseMatrix"))
    save(cbind(shared$i - 1, shared$j - 1, shared$x), paste0(name, "_shared"))
  }
}
assignInNamespace("AnnoyNN", annoy, "Seurat")

# --- DESeq2 --------------------------------------------------------------------------

for (case in readLines(input("deseq2_cases.txt"))) {
  counts <- t(read_matrix(paste0("deseq2_", case, "_counts.csv")))
  samples <- read.csv(input(paste0("deseq2_", case, "_samples.csv")), stringsAsFactors = TRUE)
  mode(counts) <- "integer"
  design <- if ("donor" %in% names(samples)) ~ donor + condition else ~ condition
  data <- DESeqDataSetFromMatrix(counts, samples, design)
  # DESeq2 falls back to a local regression where the parametric trend fails; cytoplex
  # and PyDESeq2 to the mean (deviations.md), so the case for it asks for the mean.
  fitted <- DESeq(data, quiet = TRUE,
                  fitType = if (startsWith(case, "mean")) "mean" else "parametric")
  cat(case, "trend:", attr(dispersionFunction(fitted), "fitType"), "\n")
  found <- results(fitted, contrast = c("condition", "stim", "ctrl"), alpha = 0.05)
  save(as.data.frame(found)[c("baseMean", "log2FoldChange", "lfcSE", "stat", "pvalue", "padj")],
       paste0("deseq2_", case))
}

# --- SoupX ---------------------------------------------------------------------------

counts <- t(as(readMM(input("soupx_counts.mtx")), "CsparseMatrix"))
dimnames(counts) <- list(paste0("g", seq_len(nrow(counts))), paste0("c", seq_len(ncol(counts))))
soup <- rowSums(counts)
channel <- SoupX::SoupChannel(counts, counts, calcSoupProfile = FALSE)
channel <- SoupX::setSoupProfile(
  channel, data.frame(row.names = rownames(counts), est = soup / sum(soup), counts = soup)
)
channel <- SoupX::setClusters(
  channel, setNames(readLines(input("soupx_clusters.txt")), colnames(counts))
)
estimated <- SoupX::autoEstCont(channel, doPlot = FALSE, verbose = FALSE)
save(estimated$fit$rhoEst, "soupx_contamination")
shown <- as.integer(readLines(input("soupx_shown.txt"))) + 1
for (case in c("estimated", "given")) {
  used <- if (case == "given") SoupX::setContaminationFraction(channel, 0.2) else estimated
  corrected <- SoupX::adjustCounts(used, verbose = 0)
  save(colSums(corrected), paste0("soupx_", case, "_cells"))
  save(rowSums(corrected), paste0("soupx_", case, "_features"))
  save(t(as.matrix(corrected[, shown])), paste0("soupx_", case, "_shown"))
}

# --- fgsea ---------------------------------------------------------------------------

statistics <- read.csv(input("gsea_statistics.csv"))
network <- read.csv(input("gsea_network.csv"))
sets <- split(network$target, network$source)
for (group in c("a", "b")) {
  ranking <- setNames(statistics[[group]], statistics$feature)
  set.seed(1)
  found <- fgsea::fgseaSimple(sets, ranking, nperm = 100000, minSize = 5,
                              BPPARAM = BiocParallel::SerialParam())
  found <- found[match(readLines(input("gsea_sets.txt")), found$pathway), ]
  save(cbind(found$ES, found$NES, found$pval, found$size), paste0("gsea_", group))
}

packages <- c("dsb", "mclust", "limma", "Seurat", "DESeq2", "SoupX", "fgsea")
write.csv(
  data.frame(
    package = c("R", packages),
    version = c(paste(R.version$major, R.version$minor, sep = "."),
                vapply(packages, \(p) as.character(packageVersion(p)), ""))
  ),
  input("versions.csv"),
  row.names = FALSE
)
