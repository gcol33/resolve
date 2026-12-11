# RESOLVE App

Impute the habitat
([EUNIS](https://www.eea.europa.eu/en/datahub/datahubitem-view/123d0c9a-a6fa-4f2d-b887-5d8e5468faed)),
the phytosociological alliance, site metadata (altitude, slope,
location) and survey metadata (plot area, survey year) of vegetation
plots from their species composition and cover-abundance, with the
released RESOLVE models. The models were trained on the plots of the
[European Vegetation Archive (EVA)](https://euroveg.org/eva-database)
([Chytrý et al. 2016](https://doi.org/10.1111/avsc.12191)), which brings
together the plots of national and regional vegetation databases; the
models exist thanks to their custodians and the many people who recorded
and contributed these plots. The models run locally in your browser;
your files are not uploaded. The page downloads the models from Zenodo
([models](https://doi.org/10.5281/zenodo.24850496)) or from their copy
on [Hugging Face](https://huggingface.co/gcol33/resolve-models),
whichever answers first, the elevation model from Zenodo ([elevation
model](https://doi.org/10.5281/zenodo.24075925)), the map from
OpenStreetMap and, for a map download, the country boundaries from
Eurostat GISCO.

![](../logo.svg)![RESOLVE](../logo.svg)

Reading the model list…

Data

Species table: one row per species record, with plot ID, species name
(World Flora Online), and optionally cover-abundance (%), genus and
family. Columns are matched by name (Darwin Core names too); change them
below if needed.

Header table (optional): one row per plot, with plot ID, latitude and
longitude (WGS84), and year and month or a date. Where a header column
is missing on some plots, the imputed values are calibrated on the plots
that record it (opt-out).

Fuzzy match species names off up to 1 edit up to 2 edits up to 3 edits

Use the example data again

Models

Terrain correction of altitude and slope

Fit gaps using recorded plots

Impute

Workers

![](data:image/svg+xml;base64,PHN2ZyBpZD0iYnVzeS1wdWxzZSIgdmlld2JveD0iLTYgLTYgMTIgMTIiIGFyaWEtaGlkZGVuPSJ0cnVlIj48cGF0aCBkPSJNMCAtNC42VjQuNk0tNCAtMi4zTDQgMi4zTS00IDIuM0w0IC0yLjMiIC8+PC9zdmc+)
·

plots

variables imputed

species names not recognised

to impute

Plots

Points Grid

Download map (SVG)

‹

›

Plot values

«

‹

›

»

Use the plain variable columns for your plot table. Each `_source`
column marks recorded, imputed and missing values. Open `methods.csv`
for the models, gap methods and validation errors.

Download results (ZIP)

&nbsp;

&nbsp;

Each variable uses five model fits. Habitat is chosen by vote, numeric
predictions are averaged, and location uses the spherical mean. The
dictionary in columns.csv explains the agreement measures. Alliance
names and parent codes follow the [FloraVeg EuroVegChecklist, version
4](https://floraveg.eu/download/).

Altitude and slope can also be corrected with an elevation model
(Copernicus GLO-30). The correction weighs the imputed value against the
elevation model's value at the plot and over the square kilometre around
it, depending on the plot's location uncertainty, the spread of the five
values and how many of the plot's species the models know. The table
gives the elevation model's own values beside the corrected ones.

Terrain values produced using Copernicus WorldDEM-30 © DLR e.V.
2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under
COPERNICUS by the European Union and ESA; all rights reserved. The
organisations in charge of the Copernicus programme by law or by
delegation do not incur any liability for any use of the Copernicus
WorldDEM-30.

RESOLVE 1.5.0 *runs on [ONNX Runtime Web](https://onnxruntime.ai/) ***

## Citation

If you use the app, please cite RESOLVE and the models it runs, as
below.

``` text
Colling G (2026). _resolveR: Predicting Sample Outcomes from
Compositional Data_. R package version 1.5.0,
<https://github.com/gcol33/resolve>.

Colling G (2026). "RESOLVE browser app: released models as ONNX
graphs." Zenodo. doi:10.5281/zenodo.24850496
<https://doi.org/10.5281/zenodo.24850496>. Dataset.
```

BibTeX:

``` bibtex
@Manual{colling2026resolver,
  title = {resolveR: Predicting Sample Outcomes from Compositional Data},
  author = {Gilles Colling},
  year = {2026},
  url = {https://github.com/gcol33/resolve},
  note = {R package version 1.5.0},
}

@Misc{colling2026resolvemodels,
  title = {RESOLVE browser app: released models as ONNX graphs},
  author = {Gilles Colling},
  year = {2026},
  howpublished = {Zenodo},
  doi = {10.5281/zenodo.24850496},
  note = {Dataset},
}
```

Download the RESOLVE citation as
[BibTeX](https://gillescolling.com/resolve/resolveR.bib) or
[RIS](https://gillescolling.com/resolve/resolveR.ris).
