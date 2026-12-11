# Write Completed Plot Values and Their Dictionary and Methods

Writes the three tables of a suite prediction as CSV files: `plots.csv`
(one row per plot, the value to use for each variable with its source,
method and model columns), `columns.csv` (what each column holds) and
`methods.csv` (the cross-validated error of every gap-filling method).

## Usage

``` r
resolve.write_output(x, path)
```

## Arguments

- x:

  A result from
  [`resolve.predict.suite()`](https://gillescolling.com/resolve/reference/resolve.predict.suite.md).

- path:

  A directory, or a ZIP archive path ending in `.zip`.

## Value

The output path, invisibly.

## Examples

``` r
source(system.file("examples", "habitat-suite.R", package = "resolveR"))
resolve.seal_suite(suite_dir)
suite <- resolve.load_suite(suite_dir)
preds <- resolve.predict.suite(suite, species = read.csv(species), header = read.csv(plots))
out <- resolve.write_output(preds, file.path(tempdir(), "resolve-output.zip"))
utils::unzip(out, list = TRUE)$Name
```
