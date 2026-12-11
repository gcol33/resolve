"""Model suites through the Python bindings.

A small suite is written to disk -- a class vote, a mean, and a circular mean
read from a sine / cosine pair, each over members of different seeds -- then
loaded and scored from pandas DataFrames and from CSV paths. Every combined
prediction is checked against the same rule applied to the members scored one
at a time through ``Predictor``, and the manifest is checked as the contract it
is: a changed file, a wrong input column or an unknown key stops the load.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

import resolve_core as rc

from conftest import make_model_config, make_train_config, write_csv


# ---------------------------------------------------------------------------
# A suite on disk
# ---------------------------------------------------------------------------


def _plots(n: int, *, with_targets: bool, extra: bool = False):
    header, species = [], []
    for i in range(n):
        picks = [f"sp{(i + k) % 6}" for k in range(3)]
        if i >= 30:
            picks.append("sp_late")  # only in the later plots
        bearing = (41.0 * i) % 360.0
        row = [
            f"P{i}",
            f"{46.0 + 0.05 * i:.4f}",
            f"{9.0 + 0.03 * i:.4f}",
            100.0 + 5 * i,
        ]
        if with_targets:
            r = math.radians(bearing)
            row += [
                "ABC"[i % 3],
                1.0 + 0.2 * i,
                f"{math.sin(r):.6f}",
                f"{math.cos(r):.6f}",
            ]
        header.append(row)
        for rank, sp in enumerate(picks):
            species.append(
                [f"P{i}", sp, 0 if rank == 2 else 1.0 + rank, f"g{sp[-1]}", "fam"]
            )
    if extra:
        header.append(["NEW", "46.5", "9.5", 150.0])
        species += [
            ["NEW", "sp1", 3.0, "g1", "fam"],
            ["NEW", "sp_unseen", 1.0, "gz", "fam"],
        ]
    cols = ["plot", "lat", "lon", "elev"]
    if with_targets:
        cols += ["hab", "y", "asp_sin", "asp_cos"]
    return cols, header, species


def _roles():
    roles = rc.RoleMapping()
    roles.plot_id = "plot"
    roles.species_id = "taxon"
    roles.abundance = "cover"
    roles.genus = "genus"
    roles.family = "family"
    roles.latitude = "lat"
    roles.longitude = "lon"
    roles.covariates = ["elev"]
    return roles


def _config():
    cfg = rc.DatasetConfig()
    cfg.species_encoding = rc.SpeciesEncodingMode.RankPool
    cfg.pool_weighting = rc.PoolWeighting.Log1p
    cfg.zero_abundance_as = 1.0
    return cfg


def _save_member(dataset, seed: int, path: Path) -> None:
    torch.manual_seed(seed)
    model = rc.ResolveModel(
        dataset.schema,
        make_model_config(rc.SpeciesEncodingMode.RankPool, hidden_dims=[16, 8]),
    )
    trainer = rc.Trainer(model, make_train_config(max_epochs=1, batch_size=16))
    trainer.prepare_data(dataset, 0.25, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    trainer.save(str(path))


@pytest.fixture
def suite_dir(tmp_path: Path) -> Path:
    cols, header, species = _plots(40, with_targets=True)
    full_h = write_csv(tmp_path / "train_header.csv", cols, header)
    full_s = write_csv(
        tmp_path / "train_species.csv",
        ["plot", "taxon", "cover", "genus", "family"],
        species,
    )
    early_h = write_csv(tmp_path / "early_header.csv", cols, header[:30])
    early_s = write_csv(
        tmp_path / "early_species.csv",
        ["plot", "taxon", "cover", "genus", "family"],
        [r for r in species if int(r[0][1:]) < 30],
    )

    hab_ds = rc.ResolveDataset.from_csv(
        str(early_h),
        str(early_s),
        _roles(),
        [rc.TargetSpec.classification("hab", 0)],
        _config(),
    )
    y_ds = rc.ResolveDataset.from_csv(
        str(full_h), str(full_s), _roles(), [rc.TargetSpec.regression("y")], _config()
    )
    asp_ds = rc.ResolveDataset.from_csv(
        str(full_h),
        str(full_s),
        _roles(),
        [rc.TargetSpec.regression("asp_sin"), rc.TargetSpec.regression("asp_cos")],
        _config(),
    )

    root = tmp_path / "suite"
    manifest = {
        "format": "resolve-suite",
        "format_version": 1,
        "name": "pytest_suite",
        "description": "three targets, two vocabularies",
        "licence": "CC-BY-4.0",
        "engine_version": rc.__version__,
        "taxonomy": "synthetic",
        "training_scope": "40 synthetic plots",
        "inputs": {
            "plot_id": "plot",
            "species": "taxon",
            "abundance": "cover",
            "genus": "genus",
            "family": "family",
            "latitude": "lat",
            "longitude": "lon",
            "covariates": ["elev"],
            "abundance_units": "percent cover",
            "zero_abundance_as": 1.0,
        },
        "targets": [],
    }
    for name, combine, outputs, ds, seeds, extra in (
        ("hab", "vote", ["hab"], hab_ds, [0, 1, 2], {"task": "classification"}),
        (
            "y",
            "mean",
            ["y"],
            y_ds,
            [3, 4],
            {
                "task": "regression",
                "units": "m",
                "status": "experimental",
                "limit": "synthetic plots only",
            },
        ),
        (
            "aspect",
            "circular_mean",
            ["asp_sin", "asp_cos"],
            asp_ds,
            [5, 6],
            {"task": "regression", "units": "degrees", "period": 360},
        ),
    ):
        members = []
        for seed in seeds:
            rel = f"{name}/seed_{seed}/model_final.pt"
            _save_member(ds, seed, root / rel)
            members.append({"seed": seed, "file": rel})
        target: dict[str, object] = {
            "name": name,
            "combine": combine,
            "outputs": outputs,
            "status": "released",
            "members": members,
            "training": {"fixed_epochs": 13},
            "validation": {"canonical": {"metric": 0.5}},
        }
        target.update(extra)
        manifest["targets"].append(target)

    m = rc.SuiteManifest.from_json(json.dumps(manifest))
    m.seal(str(root))
    m.write(str(root))
    return root


@pytest.fixture
def scoring(tmp_path: Path):
    cols, header, species = _plots(40, with_targets=False, extra=True)
    h = pd.DataFrame(header, columns=cols)
    s = pd.DataFrame(species, columns=["plot", "taxon", "cover", "genus", "family"])
    h_path = tmp_path / "score_header.csv"
    s_path = tmp_path / "score_species.csv"
    h.to_csv(h_path, index=False)
    s.to_csv(s_path, index=False)
    return h, s, h_path, s_path


def _member_predictions(path: Path, h_path: Path, s_path: Path):
    p = rc.Predictor.load(str(path))
    cfg = p.dataset_config
    cfg.zero_abundance_as = 1.0
    ds = rc.ResolveDataset.from_csv_with_vocabs(
        str(h_path), str(s_path), _roles(), [], p.external_vocabs, cfg
    )
    return p.predict_dataset(ds)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_a_suite_combines_members_by_each_targets_rule(suite_dir, scoring):
    h, s, h_path, s_path = scoring
    suite = rc.SuitePredictor.load(str(suite_dir))
    assert suite.target_names == ["hab", "y", "aspect"]
    assert suite.n_encodings == 2

    out = suite.predict(s, header=h, keep_members=True)
    assert out.plot_ids == list(h["plot"])
    ids = out.plot_ids

    manifest = rc.SuiteManifest.read(str(suite_dir))
    stacks = {"hab": [], "hab_p": [], "y": [], "aspect": []}
    for target in manifest.targets:
        for member in target.members:
            p = _member_predictions(suite_dir / member.file, h_path, s_path)
            order = [p.plot_ids.index(i) for i in ids]
            if target.name == "hab":
                stacks["hab"].append(p.predictions["hab"][order])
                stacks["hab_p"].append(p.probabilities["hab"][order])
            elif target.name == "y":
                stacks["y"].append(p.predictions["y"][order])
            else:
                stacks["aspect"].append(
                    rc.bearing_from_components(
                        p.predictions["asp_sin"][order],
                        p.predictions["asp_cos"][order],
                        360.0,
                    )
                )

    hab = out.target("hab")
    vote = rc.combine_vote(
        torch.stack(stacks["hab"]), 3, torch.stack(stacks["hab_p"]).mean(0)
    )
    assert torch.equal(hab.value, vote.value)
    assert torch.allclose(hab.agreement, vote.agreement)
    assert torch.allclose(
        hab.probabilities, torch.stack(stacks["hab_p"]).mean(0), atol=1e-6
    )
    assert hab.class_names == ["A", "B", "C"]
    assert hab.combine == rc.SuiteCombine.Vote
    assert hab.dispersion is None

    y = out.target("y")
    mean = rc.combine_mean(torch.stack(stacks["y"]))
    assert torch.allclose(y.value, mean.value, atol=1e-5)
    assert torch.allclose(y.dispersion, mean.dispersion, atol=1e-5)
    assert y.status == rc.SuiteTargetStatus.Experimental
    assert y.limit == "synthetic plots only"

    asp = out.target("aspect")
    circ = rc.combine_circular(torch.stack(stacks["aspect"]), 360.0)
    assert torch.allclose(asp.value, circ.value, atol=1e-4)
    assert asp.members.shape == (2, len(ids))

    # sp_late is missing from the vote target's vocabulary only; sp_unseen from all.
    late = ids.index("P35")
    assert (
        hab.recognition.n_recognised[late].item()
        == hab.recognition.n_species[late].item() - 1
    )
    assert y.recognition.count_share[late].item() == 1.0
    new = ids.index("NEW")
    assert y.recognition.count_share[new].item() == pytest.approx(0.5)
    assert y.recognition.abundance_share[new].item() == pytest.approx(0.75)


def test_csv_paths_score_like_dataframes_and_flatten_to_pandas(suite_dir, scoring):
    h, s, h_path, s_path = scoring
    suite = rc.SuitePredictor.load(str(suite_dir))
    frames = suite.predict(s, header=h)
    paths = suite.predict(s_path, header=h_path)
    for a, b in zip(frames.targets, paths.targets):
        assert torch.allclose(a.value.double(), b.value.double())

    table = paths.to_pandas(probabilities=True)
    assert len(table) == len(h)
    for col in (
        "plot_id",
        "hab",
        "hab_code",
        "hab_agreement",
        "hab_prob_A",
        "y",
        "y_sd",
        "aspect",
        "aspect_circular_sd",
        "y_n_species",
        "y_recognised_share",
        "y_recognised_abundance_share",
    ):
        assert col in table.columns
    assert set(table["hab"]) <= {"A", "B", "C"}
    assert np.allclose(
        table[["hab_prob_A", "hab_prob_B", "hab_prob_C"]].sum(axis=1), 1.0, atol=1e-5
    )


def test_renamed_columns_and_a_target_subset(suite_dir, scoring):
    h, s, _, _ = scoring
    suite = rc.SuitePredictor.load(str(suite_dir), targets=["y"])
    assert suite.target_names == ["y"]
    assert suite.n_encodings == 1
    base = suite.predict(s, header=h)
    renamed = suite.predict(
        s.rename(columns={"taxon": "name"}),
        header=h.rename(columns={"elev": "altitude"}),
        columns={"species_id": "name", "covariates": ["altitude"]},
    )
    assert torch.allclose(base.target("y").value, renamed.target("y").value)
    with pytest.raises(ValueError, match="unknown key"):
        suite.predict(s, header=h, columns={"species": "name"})
    with pytest.raises(Exception, match="header table is required"):
        suite.predict(s)


def test_the_manifest_is_a_contract(suite_dir):
    manifest = rc.SuiteManifest.read(str(suite_dir))
    assert manifest.inputs.zero_abundance_as == 1.0
    assert manifest.target("aspect").period == 360.0
    assert manifest.target("hab").training == {"fixed_epochs": 13}
    assert manifest.target("hab").validation == {"canonical": {"metric": 0.5}}
    assert json.loads(manifest.to_json())["targets"][1]["status"] == "experimental"
    assert manifest.verify(str(suite_dir)) == []

    member = suite_dir / manifest.targets[1].members[0].file
    assert rc.sha256_file(str(member)) == manifest.targets[1].members[0].sha256
    data = bytearray(member.read_bytes())
    data[200] ^= 0xFF
    member.write_bytes(bytes(data))
    assert len(manifest.verify(str(suite_dir))) == 1
    with pytest.raises(Exception, match="SHA-256"):
        rc.SuitePredictor.load(str(suite_dir))
    rc.SuitePredictor.load(
        str(suite_dir), targets=["hab"]
    )  # untouched targets still load


def test_a_manifest_the_members_do_not_match_is_refused(suite_dir):
    manifest = rc.SuiteManifest.read(str(suite_dir))
    inputs = manifest.inputs
    inputs.covariates = ["slope"]
    manifest.inputs = inputs
    manifest.write(str(suite_dir))
    with pytest.raises(Exception, match="does not list in that order"):
        rc.SuitePredictor.load(str(suite_dir))

    text = json.loads(rc.SuiteManifest.read(str(suite_dir)).to_json())
    text["licnce"] = "x"
    with pytest.raises(Exception, match="licnce is not a member"):
        rc.SuiteManifest.from_json(json.dumps(text))


def test_combination_rules_and_recognition():
    vote = rc.combine_vote(torch.tensor([[0, 1, 2], [1, 1, 2], [2, 0, 2]]), 3)
    assert vote.value.tolist() == [0, 1, 2]  # first column is a three-way tie
    assert vote.agreement.tolist() == pytest.approx([1 / 3, 2 / 3, 1.0])
    probs = torch.tensor([[0.2, 0.3, 0.5], [0.4, 0.4, 0.2], [0.0, 0.0, 1.0]])
    broken = rc.combine_vote(torch.tensor([[0, 1, 2], [1, 1, 2], [2, 0, 2]]), 3, probs)
    assert broken.value.tolist() == [2, 1, 2]  # the tie goes to the most probable class

    circ = rc.combine_circular(torch.tensor([[350.0], [10.0]]), 360.0)
    assert min(circ.value.item(), 360.0 - circ.value.item()) < 1e-3

    vocab = rc.SpeciesVocab()
    records = []
    for pid, sp, a in (("p1", "a", 2.0), ("p1", "b", 2.0), ("p2", "a", 1.0)):
        r = rc.SpeciesRecord()
        r.plot_id, r.species_id, r.abundance = pid, sp, a
        records.append(r)
    vocab = rc.SpeciesVocab.from_records(records[:1], 1)
    rec = rc.compute_species_recognition(records, ["p1", "p2", "p3"], vocab)
    assert rec.count_share[0].item() == pytest.approx(0.5)
    assert rec.abundance_share[1].item() == pytest.approx(1.0)
    assert math.isnan(rec.count_share[2].item())


def test_zero_abundance_as_reaches_the_schema(tmp_path):
    header = write_csv(
        tmp_path / "h.csv", ["plot", "y"], [["a", 1], ["b", 2], ["c", 3], ["d", 4]]
    )
    species = write_csv(
        tmp_path / "s.csv",
        ["plot", "taxon", "cover"],
        [["a", "x", 0], ["b", "x", 1], ["c", "z", 2], ["d", "x", 3]],
    )
    roles = rc.RoleMapping()
    roles.plot_id, roles.species_id, roles.abundance = "plot", "taxon", "cover"
    cfg = rc.DatasetConfig()
    cfg.species_encoding = rc.SpeciesEncodingMode.RankPool
    cfg.use_taxonomy = False
    cfg.zero_abundance_as = 1.0
    ds = rc.ResolveDataset.from_csv(
        str(header), str(species), roles, [rc.TargetSpec.regression("y")], cfg
    )
    assert ds.schema.dataset_config.zero_abundance_as == 1.0
    weights = ds.pool_weights
    assert torch.allclose(weights[0], weights[1])  # a read as 1, like b


# ---------------------------------------------------------------------------
# Targets that read different parts of one contract
# ---------------------------------------------------------------------------


def _roles_reading(coordinates: bool, covariates: list[str]):
    roles = _roles()
    if not coordinates:
        roles.latitude = None
        roles.longitude = None
    roles.covariates = covariates
    return roles


@pytest.fixture
def split_suite_dir(tmp_path: Path) -> Path:
    """ "y" reads species and coordinates; "where" reads species and elev and
    predicts the plot's latitude / longitude, combined by a spherical mean."""
    cols, header, species = _plots(40, with_targets=True)
    h = write_csv(tmp_path / "train_header.csv", cols, header)
    s = write_csv(
        tmp_path / "train_species.csv",
        ["plot", "taxon", "cover", "genus", "family"],
        species,
    )
    y_ds = rc.ResolveDataset.from_csv(
        str(h),
        str(s),
        _roles_reading(True, []),
        [rc.TargetSpec.regression("y")],
        _config(),
    )
    where_ds = rc.ResolveDataset.from_csv(
        str(h),
        str(s),
        _roles_reading(False, ["elev"]),
        [rc.TargetSpec.regression("lat"), rc.TargetSpec.regression("lon")],
        _config(),
    )
    root = tmp_path / "split"
    targets = []
    for name, combine, outputs, units, inputs, ds, seeds in (
        (
            "y",
            "mean",
            ["y"],
            "m",
            {"coordinates": True, "covariates": []},
            y_ds,
            [0, 1],
        ),
        (
            "where",
            "spherical_mean",
            ["lat", "lon"],
            "degrees",
            {"coordinates": False, "covariates": ["elev"]},
            where_ds,
            [2, 3, 4],
        ),
    ):
        members = []
        for seed in seeds:
            rel = f"{name}/seed_{seed}/model_final.pt"
            _save_member(ds, seed, root / rel)
            members.append({"seed": seed, "file": rel})
        targets.append(
            {
                "name": name,
                "task": "regression",
                "combine": combine,
                "outputs": outputs,
                "units": units,
                "inputs": inputs,
                "status": "released",
                "members": members,
            }
        )
    manifest = {
        "format": "resolve-suite",
        "format_version": 2,
        "name": "split_suite",
        "licence": "CC-BY-4.0",
        "engine_version": rc.__version__,
        "taxonomy": "synthetic",
        "training_scope": "40 synthetic plots",
        "inputs": {
            "plot_id": "plot",
            "species": "taxon",
            "abundance": "cover",
            "genus": "genus",
            "family": "family",
            "latitude": "lat",
            "longitude": "lon",
            "covariates": ["elev"],
            "zero_abundance_as": 1.0,
        },
        "targets": targets,
    }
    m = rc.SuiteManifest.from_json(json.dumps(manifest))
    m.seal(str(root))
    m.write(str(root))
    return root


def test_each_target_reads_its_own_columns(split_suite_dir, scoring):
    h, s, h_path, s_path = scoring
    manifest = rc.SuiteManifest.read(str(split_suite_dir))
    assert manifest.format_version == 2
    assert manifest.target("y").inputs == rc.SuiteTargetInputs(coordinates=True)
    assert manifest.target("where").inputs.covariates == ["elev"]
    assert manifest.inputs_of(manifest.target("where")).coordinates is False

    suite = rc.SuitePredictor.load(str(split_suite_dir))
    assert suite.n_encodings == 2
    out = suite.predict(s, header=h, keep_members=True)
    ids = out.plot_ids

    def member_values(target, roles):
        stack = []
        for member in manifest.target(target).members:
            p = rc.Predictor.load(str(split_suite_dir / member.file))
            cfg = p.dataset_config
            cfg.zero_abundance_as = 1.0
            ds = rc.ResolveDataset.from_csv_with_vocabs(
                str(h_path), str(s_path), roles, [], p.external_vocabs, cfg
            )
            pred = p.predict_dataset(ds)
            order = [pred.plot_ids.index(i) for i in ids]
            stack.append({k: v[order] for k, v in pred.predictions.items()})
        return stack

    ys = member_values("y", _roles_reading(True, []))
    y = out.target("y")
    assert torch.allclose(
        y.value, rc.combine_mean(torch.stack([m["y"] for m in ys])).value, atol=1e-5
    )

    wh = member_values("where", _roles_reading(False, ["elev"]))
    points = torch.stack([torch.stack([m["lat"], m["lon"]], 1) for m in wh])
    where = out.target("where")
    sphere = rc.combine_spherical(points)
    assert where.combine == rc.SuiteCombine.SphericalMean
    assert where.dispersion_units == "km"
    assert where.value.shape == (len(ids), 2)
    assert where.members.shape == (3, len(ids), 2)
    assert torch.allclose(where.value, sphere.value, atol=1e-4)
    assert torch.allclose(where.dispersion, sphere.dispersion, atol=1e-3)

    table = out.to_pandas(details=True)
    for col in (
        "where_latitude",
        "where_longitude",
        "where_spread_km",
        "where_fit2_latitude",
        "where_fit4_longitude",
        "y",
        "y_sd",
    ):
        assert col in table.columns
    assert np.allclose(table["where_latitude"], where.value[:, 0].numpy())


def test_declared_inputs_are_checked_against_the_contract(split_suite_dir):
    text = json.loads(rc.SuiteManifest.read(str(split_suite_dir)).to_json())
    text["targets"][0]["inputs"]["covariates"] = ["slope"]
    with pytest.raises(
        Exception, match="'slope' is not a column of the input contract"
    ):
        rc.SuiteManifest.from_json(json.dumps(text)).validate()
    text = json.loads(rc.SuiteManifest.read(str(split_suite_dir)).to_json())
    text["format_version"] = 1
    with pytest.raises(Exception, match="need version 2"):
        rc.SuiteManifest.from_json(json.dumps(text))


def test_a_spherical_mean_averages_across_the_antimeridian():
    c = torch.tensor([[[0.0, 179.0]], [[0.0, -179.0]]], dtype=torch.float64)
    out = rc.combine_spherical(c)
    assert abs(out.value[0, 0].item()) < 1e-4
    assert abs(abs(out.value[0, 1].item()) - 180.0) < 1e-4
    assert out.dispersion[0].item() == pytest.approx(
        rc.EARTH_RADIUS_KM * math.pi / 180, rel=1e-4
    )


def test_the_prediction_table_is_the_engines(suite_dir, scoring):
    h, s, _, _ = scoring
    suite = rc.SuitePredictor.load(str(suite_dir))
    out = suite.predict(s, header=h, keep_members=True)
    columns = rc.suite_prediction_columns(out, probabilities=True)
    table = out.to_pandas(probabilities=True)
    assert list(table.columns) == [name for name, _ in columns]
    values = dict(columns)
    assert isinstance(values["hab"], list) and values["hab"] == list(table["hab"])
    assert values["hab_code"].dtype == torch.int64
    assert values["y"].dtype == torch.float32
    assert "hab_prob_A" not in out.to_pandas().columns
    members = [c for c in table.columns if c.startswith("hab_fit")]
    assert members and set(table[members[0]]) <= {"A", "B", "C"}


def test_one_member_has_no_spread_and_cancelling_bearings_no_mean():
    one = torch.tensor([[10.0, 20.0]])
    assert math.isnan(rc.combine_circular(one, 360.0).dispersion[0].item())
    assert math.isnan(rc.combine_mean(one).dispersion[0].item())
    opposite = torch.tensor([[0.0], [180.0]])
    out = rc.combine_circular(opposite, 360.0)
    assert math.isnan(out.value[0].item()) and math.isnan(out.dispersion[0].item())


def test_a_member_states_the_zero_abundance_it_was_trained_under(suite_dir):
    manifest = rc.SuiteManifest.read(str(suite_dir))
    target = manifest.targets[1]
    members = list(target.members)
    members[0].zero_abundance_as = 1.0
    target.members = members
    targets = list(manifest.targets)
    targets[1] = target
    manifest.targets = targets
    assert manifest.format_version == 3
    manifest.write(str(suite_dir))
    back = rc.SuiteManifest.read(str(suite_dir))
    assert back.targets[1].members[0].zero_abundance_as == 1.0
    rc.SuitePredictor.load(str(suite_dir))
    assert back.verify(str(suite_dir), targets=["hab"]) == []


def _recorded_scoring(tmp_path: Path):
    """The scoring plots with recorded values: y on all but every fourth plot,
    the bearing on all but every fifth, and a survey year."""
    cols, header, species = _plots(40, with_targets=True)
    h = pd.DataFrame(header, columns=cols)
    h["y_rec"] = [None if i % 4 == 0 else v for i, v in enumerate(h["y"])]
    h["asp_rec"] = [
        None if i % 5 == 0 else (41.0 * i) % 360.0 for i in range(len(h))
    ]
    h["year"] = [1980 + i for i in range(len(h))]
    h = h.drop(columns=["hab", "y", "asp_sin", "asp_cos"])
    s = pd.DataFrame(species, columns=["plot", "taxon", "cover", "genus", "family"])
    return h, s


def test_suite_gap_fitting_adds_fitted_columns_and_reports(suite_dir, tmp_path):
    h, s = _recorded_scoring(tmp_path)
    suite = rc.SuitePredictor.load(str(suite_dir))
    columns = {"recorded": {"y": "y_rec", "aspect": "asp_rec"}, "survey_year": "year"}
    out = suite.predict(s, h, columns=columns, gap_fitting=True)
    y = out.target("y")
    assert y.gap_fit is not None
    assert out.target("hab").gap_fit is None
    report = y.gap_fit.report
    assert report["n_gaps"] == 10
    assert report["axes"]["years"]["matched"]
    assert out.target("aspect").gap_fit.report["scale"] == "circular"

    frame = out.to_pandas()
    assert list(frame) == out.tables["columns"]["name"].tolist()
    assert frame["y_source"].iloc[1] == "recorded"
    assert pd.isna(frame["y_method"].iloc[1])
    assert frame["y_source"].iloc[0] == "imputed"
    assert frame["y_m"].iloc[1] == pytest.approx(h["y_rec"].iloc[1], abs=1e-4)
    # The raw prediction is left as it is.
    plain = suite.predict(s, h)
    assert torch.equal(y.value, plain.target("y").value)

    # CSV paths and a dict config score the same.
    h.to_csv(tmp_path / "rec_header.csv", index=False)
    s.to_csv(tmp_path / "rec_species.csv", index=False)
    by_path = suite.predict(
        tmp_path / "rec_species.csv",
        tmp_path / "rec_header.csv",
        columns=columns,
        gap_fitting={"candidates": ["local_constant", "resolve", "offset_slope"]},
    )
    assert by_path.target("y").gap_fit.report["groups"]["located"]["method"] in (
        "local_constant",
        "resolve",
        "offset_slope",
    )
    recorded_classes = suite.predict(s, h.assign(hab_rec="B"), columns={"recorded": {"hab": "hab_rec"}})
    assert recorded_classes.to_pandas()["hab"].eq("B").all()
    fixed = suite.predict(s, h, columns=columns, gap_fitting={"candidates": {"y": {"located": "resolve"}}})
    group = fixed.tables["methods"].query("variable == 'y' and gap_group == 'located'").iloc[0]
    assert group.selection == "user" and group.selected_method == "resolve"
    assert group.procedure_cv_error == pytest.approx(group.raw_model_cv_error)
    fixed.write(tmp_path / "tables.zip")
    from zipfile import ZipFile
    with ZipFile(tmp_path / "tables.zip") as archive:
        assert set(archive.namelist()) == {"plots.csv", "methods.csv", "columns.csv"}



def test_a_plot_with_no_recognised_species_is_not_imputed(suite_dir, tmp_path):
    h, s = _recorded_scoring(tmp_path)
    alien = pd.DataFrame([["ALIEN", "46.3", "9.2", 140.0, None, None, 2001]], columns=h.columns)
    h = pd.concat([h, alien], ignore_index=True)
    s = pd.concat(
        [s, pd.DataFrame([["ALIEN", "sp_q", 2.0, "gq", "fam"], ["ALIEN", "sp_r", 1.0, "gr", "fam"]],
                         columns=s.columns)],
        ignore_index=True,
    )
    suite = rc.SuitePredictor.load(str(suite_dir))
    out = suite.predict(s, h, keep_members=True)
    a = out.plot_ids.index("ALIEN")
    for t in out.targets:
        assert not bool(t.imputed[a]), t.name
        assert int(t.imputed.sum()) == len(out.plot_ids) - 1
    assert int(out.target("hab").value[a]) == -1
    assert math.isnan(float(out.target("y").value[a]))
    assert torch.isnan(out.target("y").members[:, a]).all()
    assert math.isnan(float(out.target("aspect").value[a]))

    frame = out.to_pandas()
    row = frame.index[frame["PlotObservationID"] == "ALIEN"][0]
    assert pd.isna(frame["hab"].iloc[row])
    assert frame["hab_source"].iloc[row] == "missing"
    assert frame["y_source"].iloc[0] == "imputed"
    assert pd.isna(frame["y_m"].iloc[row])

    fitted = suite.predict(s, h, columns={"recorded": {"y": "y_rec"}}, gap_fitting=True)
    fit = fitted.target("y").gap_fit
    assert fit.report["n_not_imputed"] == 1
    assert fit.report["n_gaps"] == 10
    assert fit.method[a] == "not_imputed"
    assert math.isnan(float(fit.fitted[a]))


def test_suite_recorded_columns_without_gap_fitting_flag_recorded_plots(suite_dir, tmp_path):
    h, s = _recorded_scoring(tmp_path)
    suite = rc.SuitePredictor.load(str(suite_dir))
    columns = {"recorded": {"y": "y_rec", "aspect": "asp_rec"}}
    out = suite.predict(s, h, columns=columns, gap_fitting=False)
    y = out.target("y")
    assert y.gap_fit is None
    assert suite.predict(s, h, columns=columns, gap_fitting=None).target("y").gap_fit is None
    # Naming a recorded column fits its gaps unless gap fitting is turned off.
    assert suite.predict(s, h, columns=columns).target("y").gap_fit is not None
    assert suite.predict(s, h).target("y").gap_fit is None
    assert out.target("hab").recorded is None
    assert y.recorded.dtype == torch.bool
    expected_y = [i % 4 != 0 for i in range(len(h))]
    assert y.recorded.tolist() == expected_y
    assert out.target("aspect").recorded.tolist() == [i % 5 != 0 for i in range(len(h))]

    frame = out.to_pandas()
    assert frame["y_source"].eq("recorded").tolist() == expected_y
    assert frame.loc[expected_y, "y_m"].tolist() == pytest.approx(h.loc[expected_y, "y_rec"].tolist())
    assert frame.loc[~frame["y_source"].eq("recorded"), "y_method"].eq("resolve").all()
    assert frame.loc[~frame["y_source"].eq("recorded"), "y_m"].tolist() == frame.loc[~frame["y_source"].eq("recorded"), "y_m_model"].tolist()


    # With gap fitting the fit method carries it, and no flag column is added.
    fitted = suite.predict(s, h, columns={"recorded": {"y": "y_rec"}}, gap_fitting=True)
    assert fitted.target("y").recorded.tolist() == expected_y
    assert "y_recorded" not in fitted.to_pandas().columns

    result = suite.predict(s, h.assign(hab_rec="C"), columns={"recorded": {"hab": "hab_rec"}})
    assert result.to_pandas()["hab_source"].eq("recorded").all()


def test_a_single_model_fits_its_gaps_from_its_predictions(suite_dir, tmp_path):
    h, s = _recorded_scoring(tmp_path)
    h.to_csv(tmp_path / "rec_header.csv", index=False)
    s.to_csv(tmp_path / "rec_species.csv", index=False)
    member = suite_dir / "y" / "seed_3" / "model_final.pt"
    predictions = _member_predictions(member, tmp_path / "rec_header.csv", tmp_path / "rec_species.csv")
    columns = {"plot_id": "plot", "species_id": "taxon", "latitude": "lat", "longitude": "lon",
               "survey_year": "year", "recorded": {"y": "y_rec"}}
    fits = rc.fit_prediction_gaps(predictions, s, h, columns=columns, targets={"y": {}})
    assert set(fits) == {"y"}
    assert fits["y"].report["n_gaps"] == 10
    assert fits["y"].method.count("recorded") == 30
    # CSV paths read the same tables; the low-level pair gives the same fit.
    by_path = rc.fit_prediction_gaps(predictions, tmp_path / "rec_species.csv",
                                     tmp_path / "rec_header.csv", columns=columns,
                                     targets={"y": {"scale": "linear", "outputs": ["y"]}})
    assert torch.equal(by_path["y"].fitted, fits["y"].fitted)
    tables = rc.read_gap_tables(s, h, columns, list(predictions.plot_ids))
    low = rc.fit_prediction_gaps_tables(predictions, tables,
                                        [rc.GapFitRequest(rc.GapTarget("y"), ["y"])])
    assert torch.equal(low[0].fitted, fits["y"].fitted)


def test_plot_output_across_interfaces(suite_dir, scoring, tmp_path):
    import os
    import shutil
    import subprocess

    # These three model classes have two different ancestors at level two.
    columns, rows, species = _plots(40, with_targets=True)
    for i, row in enumerate(rows):
        row[4] = ["N11", "N12", "R21"][i % 3]
    train = write_csv(tmp_path / "habitat.csv", columns, rows)
    data = rc.ResolveDataset.from_csv(str(train), str(tmp_path / "train_species.csv"), _roles(),
                                      [rc.TargetSpec.classification("hab", 0)], _config())
    manifest_path = suite_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    habitat, altitude = manifest["targets"][:2]
    habitat["name"] = "eunis_finest"
    altitude["name"] = "altitude"
    habitat.pop("classes", None)
    for member in habitat["members"]:
        _save_member(data, member["seed"], suite_dir / member["file"])
    manifest["targets"] = [habitat, altitude]
    pack = rc.SuiteManifest.from_json(json.dumps(manifest))
    pack.seal(str(suite_dir))
    pack.write(str(suite_dir))

    h, s, _, _ = scoring
    h = h.assign(**{"Altitude (m)": [None] + [120] * (len(h)-1),
                    "coordinateUncertaintyInMeters": 60,
                    "eventDate": "31/05/1998",
                    "Alliance": "AA01A",
                    "EUNIS": ["N1", "R211"] + [""] * (len(h)-2)})
    hp, sp = tmp_path / "header.csv", tmp_path / "species.csv"
    h.to_csv(hp, index=False)
    s.to_csv(sp, index=False)
    output = rc.SuitePredictor.load(str(suite_dir)).predict(sp, hp, classification_level=3).tables
    plots = output["plots"]
    assert plots.eunis_l3[0] in ("N11", "N12") and plots.eunis_l3_source[0] == "imputed"
    assert plots.eunis_l3[1] == "R21" and plots.eunis_l3_source[1] == "recorded"
    assert plots.eunis_l3_name[1]
    assert plots.location_source.eq("recorded").all() and plots.location_uncertainty_m.eq(60).all()
    assert "location_fits_spread_km" not in plots
    assert plots.survey_year.eq(1998).all() and plots.survey_year_source.eq("recorded").all()
    assert plots.alliance.eq("AA01A").all() and plots.alliance_source.eq("recorded").all()
    assert plots.altitude_m[1] == 120
    assert list(plots) == output["columns"].name.tolist()
    root = Path(__file__).resolve().parents[2]
    if shutil.which("node"):
        js = subprocess.check_output(["node", str(root / "tests/app/schema-columns.mjs")], text=True)
        assert json.loads(js) == list(plots)
    from zipfile import ZipFile
    browser_zip = os.environ.get("RESOLVE_BROWSER_OUTPUT")
    if browser_zip:
        with ZipFile(browser_zip) as archive:
            dictionary = pd.read_csv(archive.open("columns.csv"), keep_default_na=False)
            pd.testing.assert_frame_equal(dictionary, output["columns"])
            assert pd.read_csv(archive.open("plots.csv"), nrows=0).columns.tolist() == list(plots)
            assert pd.read_csv(archive.open("methods.csv"), nrows=0).columns.tolist() == list(output["methods"])

    if not os.environ.get("RESOLVE_R_PARITY"):
        if not shutil.which("Rscript"):
            pytest.skip("Rscript is required for R suite output parity")
        check = subprocess.run(["Rscript", "--vanilla", "-e",
            "quit(status=as.integer(!requireNamespace('resolveR',quietly=TRUE) || "
            "packageVersion('resolveR') < '1.5.0' || !resolveR::resolve.available()))"], capture_output=True)
        if check.returncode:
            pytest.skip("R suite output parity requires resolveR 1.5.0 or later and its backend")
    subprocess.run(["Rscript", str(root / "tests/app/schema-parity.R"), str(suite_dir), str(sp),
                    str(hp), str(tmp_path / "r.zip")], check=True)
    with ZipFile(tmp_path / "r.zip") as archive:
        for name, frame in output.items():
            actual = pd.read_csv(archive.open(name + ".csv"), keep_default_na=False)
            assert actual.columns.tolist() == frame.columns.tolist()
            assert len(actual) == len(frame)
        dictionary = pd.read_csv(archive.open("columns.csv"), keep_default_na=False)
        pd.testing.assert_frame_equal(dictionary, output["columns"])
