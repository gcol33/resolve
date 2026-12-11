import { GAP_METHODS } from "./gaps.js";

// All axes of a recorded location come from the same observation.
export function completeNumeric(records, models, fit, eligible) {
  const values = records.map(() => []);
  const source = [], method = [];
  for (let p = 0; p < records[0].length; p++) {
    const recorded = records.every((axis) => Number.isFinite(axis[p]));
    const row = records.map((axis, j) => recorded ? axis[p] : fit
      ? fit.fitted[p * records.length + j] : models?.[j][p]);
    const filled = !recorded && eligible?.[p] && row.every(Number.isFinite);
    source.push(recorded ? "recorded" : filled ? "imputed" : "missing");
    method.push(filled ? GAP_METHODS[fit ? fit.method[p] : 1] : "");
    row.forEach((v, j) => values[j].push(recorded || filled ? v : NaN));
  }
  return { values, source, method };
}

export function allianceLookup(units) {
  const aliases = new Map(), names = {};
  for (const [code, labels] of Object.entries(units)) {
    names[code] = labels[0];
    for (const alias of [code, ...labels].filter(Boolean)) aliases.set(alias.trim(), code);
  }
  const codeOf = value => {
    const code = String(value ?? "").trim();
    if (aliases.has(code)) return aliases.get(code);
    const parent = code.slice(0, 5);
    return names[parent] && /^[A-Z]{2}\d{2}[A-Z][.\d-]/.test(code) ? parent : code;
  };
  return { codeOf, names, isParent: code => Boolean(names[code]) && code.length < 5 };
}

// A recorded parent restricts the classes available to each model fit.
export function recordedClass(entry, level, ancestors = new Map(), hierarchy = null) {
  const raw = String(entry ?? "").trim();
  const code = hierarchy ? hierarchy.codeOf(raw) : level ? raw.replaceAll(".", "") : raw;
  const parent = level ? code.length < level : hierarchy?.isParent(code);
  if (!code || parent) return { value: "", parent: code };
  return { value: ancestors.get(raw) || (level ? code.slice(0, level) : code), parent: "" };
}

// The displayed class determines both its vote share and its probability.
export function completeClasses(members, classes, recorded, eligible, level, ancestors = new Map(), hierarchy = null) {
  const index = new Map(classes.map((code, i) => [code, i]));
  const value = [], source = [], agreement = [], probability = [];
  for (const [p, entry] of recorded.entries()) {
    const record = recordedClass(entry, level, ancestors, hierarchy);
    const allowed = classes.flatMap((c, i) => (!record.parent || c.startsWith(record.parent)) ? [i] : []);
    const votes = new Uint32Array(classes.length), mean = new Float64Array(classes.length);
    let valid = members.length > 0 && Boolean(eligible?.[p]) && allowed.length > 0;
    for (const probs of valid ? members : []) {
      const offset = p * classes.length;
      const mass = record.parent ? allowed.reduce((sum, i) => sum + probs[offset + i], 0) : 1;
      if (!(mass > 0)) { valid = false; break; }
      let best = allowed[0];
      for (const i of allowed) {
        mean[i] += probs[offset + i] / (members.length * mass);
        if (probs[offset + i] > probs[offset + best]) best = i;
      }
      votes[best]++;
    }
    const winner = valid ? allowed.reduce((a, b) => votes[b] > votes[a] ||
      (votes[b] === votes[a] && mean[b] > mean[a]) ? b : a) : undefined;
    const shown = record.value || classes[winner] || "";
    const i = index.get(shown);
    value.push(shown);
    source.push(record.value ? "recorded" : shown ? "imputed" : "missing");
    agreement.push(valid && i !== undefined ? votes[i] / members.length : NaN);
    probability.push(valid && i !== undefined ? mean[i] : NaN);
  }
  return { value, source, agreement, probability };
}

export function outputColumns(schema, fields) {
  const groups = new Map(schema.columns.map(c => [c.group, []]));
  for (const column of schema.columns) {
    const values = fields[column.target]?.[column.role];
    if (values != null) groups.get(column.group).push({ ...column, values });
  }
  return [...groups.values()].flat();
}

function csv(names, rows) {
  const escape = value => {
    if (value == null || typeof value === "number" && !Number.isFinite(value)) return "";
    const s = String(value);
    return /[",\r\n]/.test(s) ? '"' + s.replaceAll('"', '""') + '"' : s;
  };
  return [names, ...rows].map(row => row.map(escape).join(",")).join("\r\n") + "\r\n";
}

const crcTable = Uint32Array.from({ length: 256 }, (_, i) => {
  for (let bit = 0; bit < 8; bit++) i = (i >>> 1) ^ ((i & 1) ? 0xedb88320 : 0);
  return i >>> 0;
});

// Store each UTF-8 CSV with its CRC and offset in the ZIP central directory.
function zip(files) {
  const entries = [], central = [];
  const encoder = new TextEncoder();
  let offset = 0, centralSize = 0;
  for (const [name, content] of files) {
    const bytes = encoder.encode(content), filename = encoder.encode(name);
    let crc = 0xffffffff;
    for (const byte of bytes) crc = (crc >>> 8) ^ crcTable[(crc ^ byte) & 255];
    crc ^= 0xffffffff;
    const header = new Uint8Array(30), directory = new Uint8Array(46);
    for (const [buffer, local] of [[header, true], [directory, false]]) {
      const d = new DataView(buffer.buffer), shift = local ? 0 : 2;
      d.setUint32(0, local ? 0x04034b50 : 0x02014b50, true);
      d.setUint16(4, 20, true);
      d.setUint16(4 + shift, 20, true);
      d.setUint16(12 + shift, 33, true);
      d.setUint32(14 + shift, crc, true);
      d.setUint32(18 + shift, bytes.length, true);
      d.setUint32(22 + shift, bytes.length, true);
      d.setUint16(26 + shift, filename.length, true);
    }
    new DataView(directory.buffer).setUint32(42, offset, true);
    entries.push(header, filename, bytes);
    central.push(directory, filename);
    offset += header.length + filename.length + bytes.length;
    centralSize += directory.length + filename.length;
  }
  const end = new Uint8Array(22), d = new DataView(end.buffer);
  d.setUint32(0, 0x06054b50, true);
  d.setUint16(8, files.length, true);
  d.setUint16(10, files.length, true);
  d.setUint32(12, centralSize, true);
  d.setUint32(16, offset, true);
  return new Blob([...entries, ...central, end], { type: "application/zip" });
}

export function outputZip(schema, cols, methods) {
  const fields = schema.dictionary_fields, keys = schema.method_fields;
  return zip([
    ["plots.csv", csv(cols.map(c => c.name), Array.from(cols[0].values, (_, p) => cols.map(c => c.values[p])))],
    ["columns.csv", csv(fields, cols.map(c => fields.map(k => c[k])))],
    ["methods.csv", csv(keys, methods.map(row => keys.map(k => row[k])))],
  ]);
}
