# Sustained update and fixed-L recall curves from the batch-level CSV.
root <- commandArgs(trailingOnly = TRUE)[1]
rows <- read.csv(file.path(root, "batches.csv"), stringsAsFactors = FALSE)
pdf(file.path(root, "update-curves.pdf"), width = 8.5, height = 6.5, useDingbats = FALSE)
palette <- c("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#564B94")
panels <- function(data, variants, title) {
  for (measure in c("throughput", "recall")) {
    y <- if (measure == "recall") 100 * data[, measure] else data[, measure]
    draw <- range(y, finite = TRUE)
    if (diff(draw) == 0) draw <- draw + c(-0.5, 0.5)
    plot(NA, xlim = c(1, max(data$batch)), ylim = draw, xlab = "Update batch",
         ylab = if (measure == "recall") "ID Recall@10 (%)" else "Updates per second",
         main = title, xaxt = "n")
    axis(1, at = seq_len(max(data$batch)))
    grid(col = "#E0E0E0", lty = 1)
    for (i in seq_along(variants)) {
      select <- which(data$case == variants[i])
      select <- select[order(data$batch[select])]
      lines(data$batch[select], y[select], type = "o", lwd = 1.6,
            pch = 14 + i, col = palette[i])
    }
    legend("bottomright", variants, col = palette[seq_along(variants)],
           pch = 14 + seq_along(variants), lty = 1, bty = "n", cex = 0.72)
  }
}
for (op in c("insert", "delete")) {
  par(mfrow = c(2, 1), mar = c(4.2, 4.6, 2.8, 1))
  arms <- paste(c("G1", "G2", "G3"), op, sep = "-")
  panels(rows[rows$case %in% arms, ], arms, paste("Laion 2M main comparison", op))
  arms <- c(paste("G3", op, sep = "-"), unique(rows$case[rows$op == op & rows$ablation != ""]))
  panels(rows[rows$case %in% arms, ], arms, paste("Laion 2M G3 ablations", op))
}
invisible(dev.off())
