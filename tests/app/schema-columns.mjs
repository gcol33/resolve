import { readFileSync } from "node:fs";
import { outputColumns } from "../../r/pkgdown/assets/app/output.js";

const schema = JSON.parse(readFileSync(new URL("../../docs/app/output.json", import.meta.url)));
const columnData = roles => Object.fromEntries(roles.split(" ").map(role => [role, []]));
const fields = {
  _: columnData("id share eligible"),
  altitude: columnData("value source method model spread"),
  year: columnData("value source method"),
  alliance: columnData("value name source"),
  location: columnData("latitude longitude source method uncertainty"),
  eunis_l3: columnData("value name source agreement probability"),
};
console.log(JSON.stringify(outputColumns(schema, fields).map(column => column.name)));

