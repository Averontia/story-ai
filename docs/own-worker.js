// Runs Story AI's own AI (own-ai.js) in the background so the page stays smooth while it writes.
// Downloads the model from Hugging Face once, keeps it in the browser's storage, and works offline after that.
import { Model, Tokenizer, pick } from "./own-ai.js";

const CACHE = "storyai-own-v1";
const FILES = ["config.json", "tokenizer.json", "check.json", "weights.bin"];
let model = null, tok = null, cfg = null, stopNow = false, busy = false;

const post = (m) => self.postMessage(m);
// Lets "stop" messages through between word pieces.
const chan = new MessageChannel();
let wake = null;
chan.port1.onmessage = () => { const w = wake; wake = null; if (w) w(); };
const breathe = () => new Promise((r) => { wake = r; chan.port2.postMessage(0); });

async function latestVersion(repo, cache) {
  const key = "https://storyai.local/latest/" + repo;
  try {
    const ctl = new AbortController(), timer = setTimeout(() => ctl.abort(), 8000);
    const res = await fetch("https://huggingface.co/api/models/" + repo, { signal: ctl.signal, cache: "no-store" });
    clearTimeout(timer);
    if (res.status === 401 || res.status === 404) throw Object.assign(new Error("This model hasn't been made yet."), { code: "not_made" });
    if (res.ok) {
      const sha = (await res.json()).sha;
      if (sha) { await cache.put(key, new Response(JSON.stringify({ sha }))); return sha; }
    }
  } catch (e) { if (e.code === "not_made") throw e; /* offline: use the saved copy */ }
  const hit = await cache.match(key);
  if (hit) return (await hit.json()).sha;
  throw Object.assign(new Error("Not downloaded yet, and there's no internet."), { code: "offline" });
}

async function getFile(cache, url, onBytes) {
  const hit = await cache.match(url);
  if (hit) return hit.arrayBuffer();
  const res = await fetch(url);
  if (!res.ok) throw Object.assign(new Error("Download failed (" + res.status + ")"), { code: res.status === 404 ? "not_made" : "network" });
  const total = +res.headers.get("content-length") || 0, reader = res.body.getReader(), parts = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value); got += value.length;
    onBytes(got, total);
  }
  const blob = new Blob(parts);
  await cache.put(url, new Response(blob));
  return blob.arrayBuffer();
}

async function load(repo, testBase) {
  const cache = await caches.open(CACHE);
  post({ type: "progress", progress: 0, text: "Checking for the newest version..." });
  // testBase: a folder of model files to use instead of Hugging Face (only for testing the app)
  const sha = testBase ? "test" : await latestVersion(repo, cache);
  const base = testBase || "https://huggingface.co/" + repo + "/resolve/" + sha + "/";
  const bufs = {};
  for (const f of FILES) {
    bufs[f] = await getFile(cache, base + f, (got, total) => {
      if (f === "weights.bin") post({ type: "progress", progress: total ? got / total : 0, text: "Downloading: " + (got / 1e6).toFixed(0) + (total ? " of " + (total / 1e6).toFixed(0) : "") + " MB" });
    });
  }
  // older versions of the model are no longer needed
  if (!testBase) for (const req of await cache.keys()) if (req.url.includes("/" + repo + "/resolve/") && !req.url.includes(sha)) await cache.delete(req);
  post({ type: "progress", progress: 1, text: "Starting..." });
  const txt = (b) => JSON.parse(new TextDecoder().decode(b));
  cfg = txt(bufs["config.json"]);
  tok = new Tokenizer(txt(bufs["tokenizer.json"]));
  model = new Model(cfg, bufs["weights.bin"]);
  // Self-check against numbers worked out when the model was packed.
  const check = txt(bufs["check.json"]);
  const encodeOk = check.encode.every((t) => JSON.stringify(tok.encode(t.text)) === JSON.stringify(t.ids));
  model.reset();
  const got = model.forward(check.ids);
  let diff = 0;
  for (let i = 0; i < check.last.length; i++) diff = Math.max(diff, Math.abs(got[i] - check.last[i]));
  model.reset();
  return { encodeOk, mathOk: diff < 0.05, diff, minutes: cfg.minutes, version: sha.slice(0, 7) };
}

// Turns the text into word pieces the way the model saw them while learning. A paragraph break at the very end
// is split like one that has text after it ("\n" "\n"), not as one rare "\n\n" piece.
function encodeText(text) {
  if (!text) return [];
  if (/\n$/.test(text)) { const ids = tok.encode(text + "A"); ids.pop(); return ids; }
  return tok.encode(text);
}

async function generate(m) {
  const card = tok.encode(m.card || "").slice(0, 200);
  const maxNew = Math.min(m.maxTokens || 300, cfg.ctx - card.length - 40);
  let text = encodeText(m.text || "");
  const room = cfg.ctx - maxNew - card.length - 2;
  if (text.length > room) text = text.slice(text.length - room);
  const ids = [cfg.bos].concat(card, [cfg.sep], text);
  model.reset();
  // Read the prompt in pieces, so a Stop press gets through.
  let logits = null;
  for (let i = 0; i < ids.length; i += 64) {
    logits = model.forward(ids.slice(i, i + 64));
    await breathe();
    if (stopNow) return { text: "", reason: "stopped" };
  }
  const dec = tok.decoder(), recent = ids.slice(-96), ban = [cfg.pad, cfg.bos, cfg.sep];
  const opts = { temperature: m.temperature == null ? 0.8 : m.temperature, topP: m.topP || 0.9, repeat: m.repeat || 1.12, ban };
  let out = "", reason = "length";
  for (let n = 0; n < maxNew; n++) {
    if (stopNow) { reason = "stopped"; break; }
    const id = pick(logits, new Set(recent), opts);
    if (id === cfg.eos) { reason = "end"; break; }
    const piece = dec(id);
    out += piece;
    recent.push(id); if (recent.length > 96) recent.shift();
    if (piece) post({ type: "text", id: m.id, text: out });
    if (m.paragraphs && (out.match(/\n\s*\n/g) || []).length >= m.paragraphs) { reason = "paragraphs"; break; }
    logits = model.forward([id]);
    await breathe();
  }
  return { text: out, reason };
}

self.onmessage = async (e) => {
  const m = e.data;
  if (m.type === "stop") { stopNow = true; return; }
  if (m.type === "load") {
    try { post({ type: "ready", info: await load(m.repo, m.testBase) }); }
    catch (err) { post({ type: "error", code: err.code || "load", message: String(err.message || err) }); }
    return;
  }
  if (m.type === "generate") {
    if (busy) { post({ type: "done", id: m.id, error: "busy" }); return; }
    busy = true; stopNow = false;
    try { const r = await generate(m); post({ type: "done", id: m.id, text: r.text, reason: r.reason }); }
    catch (err) { post({ type: "done", id: m.id, error: String(err.message || err) }); }
    finally { busy = false; stopNow = false; }
  }
};
