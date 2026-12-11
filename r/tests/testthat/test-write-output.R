fake_predictions <- function() {
  structure(list(
    plots = data.frame(PlotObservationID = c("a", "b"), altitude_m = c(812.5, NA),
                       eunis_l1 = c("R", "T"), note = c("Wiese über 800 m", "")),
    columns = data.frame(name = c("PlotObservationID", "altitude_m"),
                         label = c("Plot ID", "Altitude (m)")),
    methods = data.frame(variable = "altitude_m", method = "local_constant", cv_error = 22.16)
  ), class = "resolve_suite_predictions")
}

test_that("a ZIP holds the three tables byte for byte", {
  x <- fake_predictions()
  dir <- tempfile("write-output-")
  dir.create(dir)
  on.exit(unlink(dir, recursive = TRUE), add = TRUE)
  zip <- file.path(dir, "out.zip")
  plain <- file.path(dir, "plain")
  resolve.write_output(x, plain)
  expect_identical(resolve.write_output(x, zip), zip)

  listed <- utils::unzip(zip, list = TRUE)
  expect_identical(listed$Name, c("plots.csv", "columns.csv", "methods.csv"))

  out <- file.path(dir, "unzipped")
  utils::unzip(zip, exdir = out)
  for (f in listed$Name) {
    expect_identical(readBin(file.path(out, f), "raw", 1e6), readBin(file.path(plain, f), "raw", 1e6))
  }
  back <- utils::read.csv(file.path(out, "plots.csv"), encoding = "UTF-8")
  expect_identical(back$note[1], "Wiese über 800 m")
})

test_that("the CRC-32 matches the standard check value", {
  expect_identical(resolveR:::.zip_crc32(charToRaw("123456789")), as.raw(c(0x26, 0x39, 0xf4, 0xcb)))
  expect_identical(resolveR:::.zip_crc32(raw()), as.raw(c(0, 0, 0, 0)))
})
