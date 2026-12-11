#' Write Completed Plot Values and Their Dictionary and Methods
#'
#' Writes the three tables of a suite prediction as CSV files: `plots.csv`
#' (one row per plot, the value to use for each variable with its source,
#' method and model columns), `columns.csv` (what each column holds) and
#' `methods.csv` (the cross-validated error of every gap-filling method).
#'
#' @param x A result from [resolve.predict.suite()].
#' @param path A directory, or a ZIP archive path ending in `.zip`.
#' @return The output path, invisibly.
#' @examplesIf resolveR::resolve.available()
#' source(system.file("examples", "habitat-suite.R", package = "resolveR"))
#' resolve.seal_suite(suite_dir)
#' suite <- resolve.load_suite(suite_dir)
#' preds <- resolve.predict.suite(suite, species = read.csv(species), header = read.csv(plots))
#' out <- resolve.write_output(preds, file.path(tempdir(), "resolve-output.zip"))
#' utils::unzip(out, list = TRUE)$Name
#' @export
resolve.write_output <- function(x, path) {
  stopifnot(inherits(x, "resolve_suite_predictions"), is.character(path), length(path) == 1L)
  archive <- endsWith(tolower(path), ".zip")
  folder <- if (archive) tempfile("resolve-output-") else path
  if (!dir.exists(folder) && !dir.create(folder, recursive = TRUE)) stop("Cannot create ", folder)
  if (archive) on.exit(unlink(folder, recursive = TRUE), add = TRUE)
  tables <- c("plots", "columns", "methods")
  files <- file.path(folder, paste0(tables, ".csv"))
  for (i in seq_along(tables)) {
    utils::write.csv(x[[tables[i]]], files[i], row.names = FALSE, fileEncoding = "UTF-8", na = "")
  }
  if (archive) write_stored_zip(path, files, basename(files))
  invisible(path)
}

# A ZIP archive of uncompressed ("stored") entries, as PKWARE's APPNOTE
# specifies it: a local header and the bytes per entry, then the central
# directory and its end record. Entry names are flagged UTF-8 (bit 11).
write_stored_zip <- function(path, files, names) {
  u16 <- function(v) writeBin(as.integer(v), raw(), size = 2L, endian = "little")
  u32 <- function(v) {
    v <- as.numeric(v)
    if (v >= 2^32) stop("A ZIP entry or archive larger than 4 GB needs ZIP64, which is not written")
    as.raw(floor(v / 256^(0:3)) %% 256)
  }
  now <- as.POSIXlt(Sys.time())
  dos_time <- u16(now$hour * 2048L + now$min * 32L + now$sec %/% 2L)
  dos_date <- u16((now$year - 80L) * 512L + (now$mon + 1L) * 32L + now$mday)
  flags <- u16(0x0800L)
  con <- file(path, "wb")
  on.exit(close(con), add = TRUE)
  offset <- 0
  central <- list()
  for (i in seq_along(files)) {
    data <- readBin(files[i], "raw", n = file.size(files[i]))
    name <- charToRaw(enc2utf8(names[i]))
    shared <- c(u16(20L), flags, u16(0L), dos_time, dos_date, .zip_crc32(data),
                u32(length(data)), u32(length(data)), u16(length(name)), u16(0L))
    local <- c(u32(0x04034b50), shared, name)
    writeBin(local, con)
    writeBin(data, con)
    central[[i]] <- c(u32(0x02014b50), u16(20L), shared, u16(0L), u16(0L), u16(0L),
                      u32(0), u32(offset), name)
    offset <- offset + length(local) + length(data)
  }
  directory <- unlist(central)
  writeBin(directory, con)
  writeBin(c(u32(0x06054b50), u16(0L), u16(0L), u16(length(files)), u16(length(files)),
             u32(length(directory)), u32(offset), u16(0L)), con)
  invisible(path)
}
