// Story AI's own AI: a small story-writing model made from scratch with tools/train_storyai_original.ipynb.
// Not based on Llama or any other company's model. It runs on the processor in plain JavaScript, so it needs
// no graphics chip (WebGPU) and works the same on every phone and computer.
//
// The model is a small transformer: 8 layers, 512 numbers wide, about 30 million numbers in all, stored as
// 8-bit whole numbers (about 30 MB). The maths here must match the notebook's PyTorch model and its numpy
// check (ref_forward) exactly: RMSNorm, rotary positions on the two halves of each head, SwiGLU, tied embeddings.

// ---------- word pieces (byte-level BPE, the same scheme as GPT-2) ----------
const SPLIT = /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu;

function byteMap() {   // each byte gets a printable character, so every piece of text is a plain string
  const bs = [];
  for (let i = 33; i <= 126; i++) bs.push(i);
  for (let i = 161; i <= 172; i++) bs.push(i);
  for (let i = 174; i <= 255; i++) bs.push(i);
  const cs = bs.slice();
  let n = 0;
  for (let b = 0; b < 256; b++) if (!bs.includes(b)) { bs.push(b); cs.push(256 + n); n++; }
  const enc = new Array(256), dec = new Map();
  bs.forEach((b, i) => { enc[b] = String.fromCharCode(cs[i]); dec.set(String.fromCharCode(cs[i]), b); });
  return { enc, dec };
}

export class Tokenizer {
  constructor(j) {
    this.vocab = j.vocab;                       // id -> piece
    this.ids = new Map(j.vocab.map((t, i) => [t, i]));
    this.ranks = new Map(j.merges.map((m, i) => [(Array.isArray(m) ? m : String(m).split(" ")).join(" "), i]));
    this.special = new Set([j.pad, j.bos, j.eos, j.sep]);
    const bm = byteMap();
    this.benc = bm.enc; this.bdec = bm.dec;
    this.cache = new Map();
    this.utf8 = new TextEncoder();
  }
  bpe(word) {
    const hit = this.cache.get(word);
    if (hit) return hit;
    let parts = Array.from(word);
    while (parts.length > 1) {
      let best = -1, bestRank = Infinity;
      for (let i = 0; i < parts.length - 1; i++) {
        const r = this.ranks.get(parts[i] + " " + parts[i + 1]);
        if (r !== undefined && r < bestRank) { bestRank = r; best = i; }
      }
      if (best < 0) break;
      const a = parts[best], b = parts[best + 1], next = [];
      for (let i = 0; i < parts.length; i++) {   // merge every occurrence of this pair, left to right
        if (i < parts.length - 1 && parts[i] === a && parts[i + 1] === b) { next.push(a + b); i++; }
        else next.push(parts[i]);
      }
      parts = next;
    }
    const out = parts.map((p) => this.ids.get(p));
    if (this.cache.size < 50000) this.cache.set(word, out);
    return out;
  }
  encode(text) {
    const out = [];
    for (const m of String(text).matchAll(SPLIT)) {
      let w = "";
      for (const b of this.utf8.encode(m[0])) w += this.benc[b];
      for (const id of this.bpe(w)) if (id !== undefined) out.push(id);
    }
    return out;
  }
  // Streaming decoder: a letter like "é" can be split across two pieces, so bytes wait until they form whole letters.
  decoder() {
    const td = new TextDecoder("utf-8");
    return (id) => {
      if (this.special.has(id)) return "";
      const piece = this.vocab[id] || "", bytes = new Uint8Array(piece.length);
      let n = 0;
      for (const ch of piece) { const b = this.bdec.get(ch); if (b !== undefined) bytes[n++] = b; }
      return td.decode(bytes.subarray(0, n), { stream: true });
    };
  }
  decode(ids) { const d = this.decoder(); return ids.map(d).join(""); }
}

// ---------- the model ----------
export class Model {
  constructor(cfg, buffer) {
    this.cfg = cfg;
    const d = cfg.dim, L = cfg.layers;
    this.hd = d / cfg.heads;
    const W = {};
    for (const t of cfg.tensors) {
      const size = t.shape.reduce((a, b) => a * b, 1);
      if (t.type === "q8") {   // 8-bit whole numbers, one scale per row: unpack to ordinary numbers once
        const q = new Int8Array(buffer, t.offset, size), s = new Float32Array(buffer, t.scale_offset, t.shape[0]);
        const w = new Float32Array(size), cols = t.shape[1];
        for (let r = 0; r < t.shape[0]; r++) { const sc = s[r], o = r * cols; for (let c = 0; c < cols; c++) w[o + c] = q[o + c] * sc; }
        W[t.name] = w;
      } else W[t.name] = new Float32Array(buffer.slice(t.offset, t.offset + size * 4));
    }
    this.W = W;
    this.layers = [];
    for (let i = 0; i < L; i++) {
      const p = "blocks." + i + ".";
      this.layers.push({ n1: W[p + "n1.weight"], wq: W[p + "attn.wq.weight"], wk: W[p + "attn.wk.weight"], wv: W[p + "attn.wv.weight"],
        wo: W[p + "attn.wo.weight"], n2: W[p + "n2.weight"], w1: W[p + "ffn.w1.weight"], w3: W[p + "ffn.w3.weight"], w2: W[p + "ffn.w2.weight"] });
    }
    this.emb = W["emb.weight"]; this.norm = W["norm.weight"];
    // rotary position angles, worked out once
    const half = this.hd / 2;
    this.cos = new Float32Array(cfg.ctx * half); this.sin = new Float32Array(cfg.ctx * half);
    for (let pos = 0; pos < cfg.ctx; pos++) for (let i = 0; i < half; i++) {
      const f = pos / Math.pow(cfg.theta, (2 * i) / this.hd);
      this.cos[pos * half + i] = Math.cos(f); this.sin[pos * half + i] = Math.sin(f);
    }
    this.kc = this.layers.map(() => new Float32Array(cfg.ctx * d));   // what earlier words "said" to later ones
    this.vc = this.layers.map(() => new Float32Array(cfg.ctx * d));
    this.pos = 0;
    this.logits = new Float32Array(cfg.vocab);
  }
  reset() { this.pos = 0; }

  // Reads `ids` (continuing from this.pos) and returns the scores for the word piece that comes next.
  forward(ids) {
    const cfg = this.cfg, d = cfg.dim, T = ids.length, F = cfg.ffn, H = cfg.heads, hd = this.hd, half = hd / 2, p0 = this.pos;
    if (p0 + T > cfg.ctx) throw new Error("too long for the model's memory");
    const x = new Float32Array(T * d), h = new Float32Array(T * d), q = new Float32Array(T * d), k = new Float32Array(T * d),
      v = new Float32Array(T * d), a = new Float32Array(T * d), o = new Float32Array(T * d),
      g = new Float32Array(T * F), u = new Float32Array(T * F), att = new Float32Array(p0 + T);
    for (let t = 0; t < T; t++) x.set(this.emb.subarray(ids[t] * d, ids[t] * d + d), t * d);
    const scale = 1 / Math.sqrt(hd);
    for (let li = 0; li < this.layers.length; li++) {
      const Ly = this.layers[li], kc = this.kc[li], vc = this.vc[li];
      rmsnorm(h, x, Ly.n1, T, d, cfg.eps);
      matmul(q, Ly.wq, h, T, d, d); matmul(k, Ly.wk, h, T, d, d); matmul(v, Ly.wv, h, T, d, d);
      for (let t = 0; t < T; t++) {
        const pos = p0 + t, co = pos * half;
        for (let hh = 0; hh < H; hh++) {
          const b = t * d + hh * hd;
          for (let i = 0; i < half; i++) {
            const c = this.cos[co + i], s = this.sin[co + i];
            const q1 = q[b + i], q2 = q[b + half + i]; q[b + i] = q1 * c - q2 * s; q[b + half + i] = q2 * c + q1 * s;
            const k1 = k[b + i], k2 = k[b + half + i]; k[b + i] = k1 * c - k2 * s; k[b + half + i] = k2 * c + k1 * s;
          }
        }
        kc.set(k.subarray(t * d, t * d + d), pos * d); vc.set(v.subarray(t * d, t * d + d), pos * d);
      }
      for (let t = 0; t < T; t++) {
        const last = p0 + t;
        for (let hh = 0; hh < H; hh++) {
          const qb = t * d + hh * hd;
          let mx = -Infinity;
          for (let s = 0; s <= last; s++) {
            const kb = s * d + hh * hd;
            let dot = 0;
            for (let i = 0; i < hd; i++) dot += q[qb + i] * kc[kb + i];
            dot *= scale; att[s] = dot; if (dot > mx) mx = dot;
          }
          let sum = 0;
          for (let s = 0; s <= last; s++) { const e = Math.exp(att[s] - mx); att[s] = e; sum += e; }
          const ab = t * d + hh * hd;
          for (let i = 0; i < hd; i++) a[ab + i] = 0;
          for (let s = 0; s <= last; s++) {
            const w = att[s] / sum, vb = s * d + hh * hd;
            for (let i = 0; i < hd; i++) a[ab + i] += w * vc[vb + i];
          }
        }
      }
      matmul(o, Ly.wo, a, T, d, d);
      for (let i = 0; i < T * d; i++) x[i] += o[i];
      rmsnorm(h, x, Ly.n2, T, d, cfg.eps);
      matmul(g, Ly.w1, h, T, F, d); matmul(u, Ly.w3, h, T, F, d);
      for (let i = 0; i < T * F; i++) { const z = g[i]; g[i] = (z / (1 + Math.exp(-z))) * u[i]; }
      matmul(o, Ly.w2, g, T, d, F);
      for (let i = 0; i < T * d; i++) x[i] += o[i];
    }
    this.pos += T;
    const lastX = new Float32Array(d);
    rmsnorm(lastX, x.subarray((T - 1) * d, T * d), this.norm, 1, d, cfg.eps);
    matmul(this.logits, this.emb, lastX, 1, cfg.vocab, d);
    return this.logits;
  }
}

function rmsnorm(out, x, w, T, d, eps) {
  for (let t = 0; t < T; t++) {
    const b = t * d;
    let ss = 0;
    for (let i = 0; i < d; i++) ss += x[b + i] * x[b + i];
    const r = 1 / Math.sqrt(ss / d + eps);
    for (let i = 0; i < d; i++) out[b + i] = x[b + i] * r * w[i];
  }
}
// out[t][r] = sum over c of W[r][c] * X[t][c]. Each row of W is read once and used for every word in X,
// which is what makes reading a long prompt much faster than one word at a time.
function matmul(out, W, X, T, rows, cols) {
  if (T >= 4 && rows % 4 === 0) return matmul4(out, W, X, T, rows, cols);
  for (let r = 0; r < rows; r++) {
    const wo = r * cols;
    for (let t = 0; t < T; t++) {
      const xo = t * cols;
      let s0 = 0, s1 = 0, s2 = 0, s3 = 0;
      for (let c = 0; c < cols; c += 4) {
        s0 += W[wo + c] * X[xo + c]; s1 += W[wo + c + 1] * X[xo + c + 1];
        s2 += W[wo + c + 2] * X[xo + c + 2]; s3 += W[wo + c + 3] * X[xo + c + 3];
      }
      out[t * rows + r] = s0 + s1 + s2 + s3;
    }
  }
}

// The same sum, 4 rows by 4 words at a time: each number read from memory is used 4 times instead of once.
function matmul4(out, W, X, T, rows, cols) {
  const T4 = T - (T % 4);
  for (let r = 0; r < rows; r += 4) {
    const w0 = r * cols, w1 = w0 + cols, w2 = w1 + cols, w3 = w2 + cols;
    for (let t = 0; t < T4; t += 4) {
      const x0 = t * cols, x1 = x0 + cols, x2 = x1 + cols, x3 = x2 + cols;
      let a00 = 0, a01 = 0, a02 = 0, a03 = 0, a10 = 0, a11 = 0, a12 = 0, a13 = 0,
        a20 = 0, a21 = 0, a22 = 0, a23 = 0, a30 = 0, a31 = 0, a32 = 0, a33 = 0;
      for (let c = 0; c < cols; c++) {
        const b0 = W[w0 + c], b1 = W[w1 + c], b2 = W[w2 + c], b3 = W[w3 + c];
        const y0 = X[x0 + c], y1 = X[x1 + c], y2 = X[x2 + c], y3 = X[x3 + c];
        a00 += b0 * y0; a01 += b0 * y1; a02 += b0 * y2; a03 += b0 * y3;
        a10 += b1 * y0; a11 += b1 * y1; a12 += b1 * y2; a13 += b1 * y3;
        a20 += b2 * y0; a21 += b2 * y1; a22 += b2 * y2; a23 += b2 * y3;
        a30 += b3 * y0; a31 += b3 * y1; a32 += b3 * y2; a33 += b3 * y3;
      }
      out[t * rows + r] = a00; out[(t + 1) * rows + r] = a01; out[(t + 2) * rows + r] = a02; out[(t + 3) * rows + r] = a03;
      out[t * rows + r + 1] = a10; out[(t + 1) * rows + r + 1] = a11; out[(t + 2) * rows + r + 1] = a12; out[(t + 3) * rows + r + 1] = a13;
      out[t * rows + r + 2] = a20; out[(t + 1) * rows + r + 2] = a21; out[(t + 2) * rows + r + 2] = a22; out[(t + 3) * rows + r + 2] = a23;
      out[t * rows + r + 3] = a30; out[(t + 1) * rows + r + 3] = a31; out[(t + 2) * rows + r + 3] = a32; out[(t + 3) * rows + r + 3] = a33;
    }
    for (let t = T4; t < T; t++) {   // the last few words
      const xo = t * cols;
      for (let k = 0; k < 4; k++) {
        const wo = (r + k) * cols;
        let s = 0;
        for (let c = 0; c < cols; c++) s += W[wo + c] * X[xo + c];
        out[t * rows + r + k] = s;
      }
    }
  }
}

// ---------- choosing the next word piece ----------
// temperature: higher = more surprising. topP: only the likeliest pieces that together make up this share are
// allowed. repeat: pieces used recently are made less likely, so it doesn't loop.
export function pick(logits, recent, { temperature = 0.8, topP = 0.9, repeat = 1.15, ban = [] } = {}) {
  const n = logits.length, z = new Float32Array(logits);
  for (const id of recent) z[id] = z[id] > 0 ? z[id] / repeat : z[id] * repeat;
  for (const id of ban) z[id] = -Infinity;
  if (temperature <= 0) { let b = 0; for (let i = 1; i < n; i++) if (z[i] > z[b]) b = i; return b; }
  let mx = -Infinity;
  for (let i = 0; i < n; i++) if (z[i] > mx) mx = z[i];
  const idx = [];
  let sum = 0;
  for (let i = 0; i < n; i++) { const p = Math.exp((z[i] - mx) / temperature); z[i] = p; sum += p; if (p > 1e-6) idx.push(i); }
  idx.sort((a, b) => z[b] - z[a]);
  let cut = 0, acc = 0;
  for (; cut < idx.length; cut++) { acc += z[idx[cut]] / sum; if (acc >= topP) { cut++; break; } }
  const keep = idx.slice(0, Math.max(1, cut));
  let tot = 0; for (const i of keep) tot += z[i];
  let r = Math.random() * tot;
  for (const i of keep) { r -= z[i]; if (r <= 0) return i; }
  return keep[keep.length - 1];
}
