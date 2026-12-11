import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { allianceLookup, completeClasses, completeNumeric, outputColumns } from "../../r/pkgdown/assets/app/output.js";
import { COLUMNS, encode } from "../../r/pkgdown/assets/app/resolve.js";
import { applyGapMethod } from "../../r/pkgdown/assets/app/gaps.js";

const asset = path => readFileSync(new URL(path, import.meta.url));
const schema = JSON.parse(asset("../../r/inst/schema/output.json"));

test("the dictionary shipped to every interface is identical and orders the displayed fields", () => {
  for (const file of ["output.json", "classifications.json"]) {
    for (const dir of ["r/pkgdown/assets/app", "docs/app", "src/core/python/src/resolve_core"])
      assert.deepEqual(asset(`../../${dir}/${file}`), asset(`../../r/inst/schema/${file}`));
  }
  const fields = { _: { id: [1] }, altitude: { model: [200], value: [190], method: [""], source: ["recorded"] } };
  assert.deepEqual(outputColumns(schema, fields).map(c => c.name),
                   ["PlotObservationID", "altitude_m", "altitude_source", "altitude_method", "altitude_m_model"]);
});

test("records survive either fit setting, gaps require eligibility, incomplete coordinates are replaced together", () => {
  const given = [[10, NaN, NaN, 30], [20, 45, NaN, 40]];
  const model = [[0, 1, NaN, NaN], [0, 2, NaN, NaN]], mask = [1, 1, 0, 0];
  const fit = { fitted: [10, 20, 3, 4, NaN, NaN, 30, 40], method: [-1, 0, -2, -1] };
  for (const choice of [null, fit]) {
    const out = completeNumeric(given, model, choice, mask);
    assert.deepEqual(out.source, ["recorded", "imputed", "missing", "recorded"]);
    assert.deepEqual(out.method, ["", choice ? "local_constant" : "resolve", "", ""]);
    assert.deepEqual(out.values, [[10, choice ? 3 : 1, NaN, 30], [20, choice ? 4 : 2, NaN, 40]]);
  }
  assert.deepEqual(completeNumeric([[50], [10]], null, null).values, [[50], [10]]);
});

test("coarser EUNIS records condition each fit before voting, finer records retain their ancestor", () => {
  const classes = ["N11", "N12", "R21"];
  const fits = [[.1, .2, .7], [.1, .3, .6], [.3, .1, .6]].map(row => [...row,...row,...row,...row]);
  const out = completeClasses(fits, classes, ["N.1", "R211", "P", "R211"], [1, 1, 1, 0], 3);
  assert.deepEqual(out.value, ["N12","R21","","R21"]);
  assert.deepEqual(out.source, ["imputed","recorded","missing","recorded"]);
  assert.equal(out.agreement[0], 2/3);
  assert.ok(Math.abs(out.probability[0] - (2/3 + .75 + .25)/3) < 1e-12);
  assert.ok(Number.isNaN(out.probability[3]));
});

test("alliance order names and codes restrict votes to checklist children", () => {
  const h = allianceLookup(JSON.parse(asset("../../r/inst/schema/classifications.json")).alliance);
  assert.equal(h.codeOf("Abieti-Piceion"), "BA06B");
  const classes = ["BA06B", "AA01A"];
  const out = completeClasses([[.05,.95,.05,.95]], classes, ["PIC-06","Abieti-Piceion"], [1,1], 0, new Map(), h);
  assert.deepEqual(out.value, ["BA06B","BA06B"]);
  assert.deepEqual(out.source, ["imputed","recorded"]);
  assert.equal(out.probability[0], 1);
});

test("recognised share is undefined for an empty plot or zero total weight", () => {
  const meta = { species: ["","grass"], genera: [""], families: [""], selection: "all", covariates: [],
                 continuous_width: 0, zero_abundance_as: 0, pool_species_cap: 4, pool_weighting: "abundance" };
  const header = ["empty","zero","positive"].map(id => ({[COLUMNS.plot]:id}));
  const species = [["zero",0],["positive",1]].map(([id,cover]) =>
    ({[COLUMNS.plot]:id,[COLUMNS.species]:"grass",[COLUMNS.abundance]:cover}));
  assert.deepEqual([...encode(meta, header, species).recognisedShare], [NaN,NaN,1]);
});

test("missing predictors give the row the centre and the local_constant code", () => {
  const result = applyGapMethod({ n: 2, d: 2, v: [11,21,NaN,40] }, [12,22], [0,1], 3);
  assert.deepEqual([...result.used], [3,0]);
  assert.deepEqual([...result.query.v], [11,21,12,22]);
});
