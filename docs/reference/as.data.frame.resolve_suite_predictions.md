# Flatten Suite Predictions to One Row per Plot

The plot table keeps recorded values, fills eligible gaps, and reports
provenance before model diagnostics. See `x$columns` for the dictionary.

## Usage

``` r
# S3 method for class 'resolve_suite_predictions'
as.data.frame(
  x,
  row.names = NULL,
  optional = FALSE,
  probabilities = FALSE,
  details = probabilities,
  ...
)
```

## Arguments

- x:

  A `resolve_suite_predictions` object from
  [`resolve.predict.suite()`](https://gillescolling.com/resolve/reference/resolve.predict.suite.md).

- row.names, optional:

  Ignored; present for the generic's signature.

- probabilities:

  Include per-class probabilities in the detailed model table.

- details:

  Return the detailed model table, including optional individual fits.

- ...:

  Unused.

## Value

A data.frame with one row per plot.
