// hr166-diffaware.js — diff-aware parity gate (doc170). Dual-env: execute_js worker (fs),
// page (fetch src/halt-r/backup/), GH node (node:fs + node:crypto).
// Rule: a claimed change whose files still hash to base => THEATER (exit 1 / FAIL verdict).
// Subsystem -> mandatory tests mapping (lossless doctrine: targeted runs only where the
// mapping proves unaffected subsystems keep their goldens; build/unknown => full suite).
const SUB_TESTS = {
  polar:     ["polar", "optstep", "fixture"],
  optimizer: ["optstep", "accum"],
  model:     ["fixture", "gradcheck", "counts"],
  streams:   ["streams", "fixture"],
  build:     ["counts", "fixture", "accum", "polar", "streams", "gradcheck", "optstep"],
};
const ALL = SUB_TESTS.build.slice();
function requiredTests(manifest) {
  const need = new Set();
  for (const c of manifest.changes || []) for (const s of c.subsystems || []) {
    (SUB_TESTS[s] || ALL).forEach(t => need.add(t));
    if (!SUB_TESTS[s]) ALL.forEach(t => need.add(t));
  }
  return [...need];
}
async function sha256Hex(bytes) {
  if (globalThis.crypto && crypto.subtle) {
    const h = await crypto.subtle.digest("SHA-256", bytes);
    return Array.from(new Uint8Array(h)).map(b => b.toString(16).padStart(2, "0")).join("");
  }
  const nc = await import("node:crypto");
  return nc.createHash("sha256").update(bytes).digest("hex");
}
async function readBytes(rel) { // rel = file name under artex dir (worker/GH) or backup (page)
  if (typeof fs !== "undefined" && fs && fs.readFile) {
    try { return await fs.readFile("scratch/halt-r/artex-dump-loop/" + rel); } catch (e) { /* fall through */ }
  }
  try {
    const nfs = await import("node:fs");
    return nfs.readFileSync(rel);
  } catch (e) { /* fall through */ }
  const r = await fetch("src/halt-r/backup/" + rel);
  if (!r.ok) throw new Error("fetch " + rel + " HTTP " + r.status);
  return new Uint8Array(await r.arrayBuffer());
}
async function readText(rel) { return new TextDecoder().decode(await readBytes(rel)); }
async function diffAwareCheck(manifest) {
  const problems = [], notes = [];
  const files = new Set();
  for (const c of manifest.changes || []) (c.files || []).forEach(f => files.add(f));
  const cur = {};
  for (const f of files) {
    try { cur[f] = await sha256Hex(await readBytes(f)); }
    catch (e) { problems.push("UNREADABLE " + f + ": " + String((e && e.message) || e) + " (gate files must be staged in the parity workspace)"); cur[f] = ""; }
  }
  for (const c of manifest.changes || []) {
    for (const f of c.files || []) {
      const base = manifest.baseShas && manifest.baseShas[f];
      if (!base) { notes.push(c.id + ": no base sha for " + f + " (recorded now as its base)"); }
      else if (cur[f] === base) problems.push("THEATER " + c.id + ": " + f + " unchanged (sha " + cur[f].slice(0, 12) + " == base) but change claimed: " + (c.claimed || ""));
      else notes.push(c.id + ": " + f + " changed " + base.slice(0, 12) + " -> " + cur[f].slice(0, 12));
    }
  }
  return {
    verdict: problems.length ? "FAIL" : "PASS",
    problems, notes, currentShas: cur,
    testsRequired: problems.length ? ALL : requiredTests(manifest),
    theaterCount: problems.length,
  };
}
async function main() {
  let manifest = null;
  try { manifest = JSON.parse(await readText("hr166-change-manifest.json")); }
  catch (e) { return { verdict: "FAIL", problems: ["manifest unreadable: " + String(e && e.message || e)], testsRequired: ALL }; }
  const out = await diffAwareCheck(manifest);
  out.manifestId = manifest.id || null;
  out.changes = (manifest.changes || []).map(c => ({ id: c.id, subsystems: c.subsystems, tests: c.testsRequired || null }));
  return out;
}
const __result = await main();
globalThis.__diffawareResult = __result;
if (typeof process !== "undefined" && process && process.stdout && typeof process.exit === "function") {
  console.log(JSON.stringify(__result, null, 1));
  process.exit(__result.verdict === "PASS" ? 0 : 1);
}
