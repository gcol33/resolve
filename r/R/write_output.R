#' Write Completed Plot Values and Their Dictionary and Methods
#'
#' @param x A result from [resolve.predict.suite()].
#' @param path A directory or a ZIP archive path ending in `.zip`.
#' @return The output path, invisibly.
#' @export
resolve.write_output <- function(x, path) {
  stopifnot(inherits(x, "resolve_suite_predictions"), is.character(path), length(path) == 1L)
  archive <- endsWith(tolower(path), ".zip")
  folder <- if (archive) tempfile("resolve-output-") else path
  if (!dir.exists(folder) && !dir.create(folder, recursive = TRUE)) stop("Cannot create ", folder)
  if (archive) on.exit(unlink(folder, recursive = TRUE), add = TRUE)
  tables <- c("plots", "columns", "methods")
  files <- paste0(tables, ".csv")
  for (i in seq_along(tables)) {
    utils::write.csv(x[[tables[i]]], file.path(folder, files[i]), row.names = FALSE,
                     fileEncoding = "UTF-8", na = "")
  }
  if (archive) {
    dest <- file.path(normalizePath(dirname(path), mustWork = TRUE), basename(path))
    old <- setwd(folder)
    on.exit(setwd(old), add = TRUE, after = FALSE)
    if (utils::zip("output.zip", files, flags = "-0q") != 0L) stop("Could not write ZIP")
    if (!file.copy("output.zip", dest, overwrite = TRUE)) stop("Could not save ", dest)
  }
  invisible(path)
}
