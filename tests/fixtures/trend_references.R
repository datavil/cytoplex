# Issue #91: what R computes for genes that change along a numeric column of the cells, the
# reference of tests/test_differential_expression_along.py.
#
# What it does: reads, from the folder given as the only argument, a table of values (cells
# are rows, genes columns) and one of cells (the column x, covariates) per case, and writes,
# per case and degrees of freedom, a CSV file of the correlation, F statistic, p-value and
# adjusted p-value of each gene, every number with 17 digits, and versions.csv. Base R only:
# splines::ns, lm and anova.
#
# What it does not: run on its own. tests/fixtures/make_trend_references.py writes the
# inputs and stores the results with their digests:
#   uv run --directory tests python -m fixtures.make_trend_references

library(splines)

folder <- commandArgs(trailingOnly = TRUE)[1]
input <- function(name) file.path(folder, name)

for (case in readLines(input("cases.txt"))) {
  values <- as.matrix(read.csv(input(paste0(case, "_values.csv")), header = FALSE))
  cells <- read.csv(input(paste0(case, "_cells.csv")), stringsAsFactors = TRUE)
  used <- is.finite(cells$x)
  values <- values[used, , drop = FALSE]
  cells <- droplevels(cells[used, , drop = FALSE])
  covariates <- setdiff(names(cells), "x")
  null <- reformulate(c("1", covariates), response = "y")
  for (df in as.integer(readLines(input(paste0(case, "_df.txt"))))) {
    curve <- ns(cells$x, df = df)
    along <- resid(lm(update(null, x ~ .), cells))
    tests <- apply(values, 2, function(y) {
      cells$y <- y
      smaller <- lm(null, cells)
      if (max(abs(resid(smaller))) < 1e-9) return(c(NA, NA, NA))
      larger <- lm(update(null, . ~ . + curve), cells)
      compared <- anova(smaller, larger)
      c(cor(along, resid(smaller)), compared$F[2], compared$`Pr(>F)`[2])
    })
    tests <- cbind(t(tests), p.adjust(tests[3, ], "BH"))
    text <- matrix(sprintf("%.17g", tests), nrow(tests))
    write.table(text, input(paste0("out_", case, "_", df, ".csv")),
                sep = ",", quote = FALSE, row.names = FALSE, col.names = FALSE)
  }
}

write.csv(data.frame(package = c("R", "splines"),
                     version = c(as.character(getRversion()),
                                 as.character(packageVersion("splines")))),
          input("versions.csv"), row.names = FALSE)
