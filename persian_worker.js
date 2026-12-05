/* PERSIAN386 Pure-Integer Web Worker (WASM + cooperative MessageChannel preemption) */
const MAX_STEPS = 64;
const NUM_LAYERS = 15;
const Q8_ONE = 256;
const RELU6_MAX = 6 * Q8_ONE;

const EXP_LUT = new Uint16Array([
  256, 248, 240, 233, 226, 219, 212, 206, 199, 193, 187, 182, 176, 171, 165, 160,
  155, 150, 146, 141, 137, 133, 129, 125, 121, 117, 114, 110, 107, 103, 100,  97,
   94,  91,  88,  86,  83,  81,  78,  76,  73,  71,  69,  67,  65,  63,  61,  59,
   57,  55,  54,  52,  50,  49,  47,  46,  44,  43,  42,  41,  39,  38,  37,  36,
   35,  34,  33,  32,  31,  30,  29,  28,  27,  26,  25,  25,  24,  23,  22,  22,
   21,  20,  20,  19,  19,  18,  17,  17,  16,  16,  15,  15,  14,  14,  14,  13,
   13,  12,  12,  12,  11,  11,  11,  10,  10,  10,   9,   9,   9,   8,   8,   8,
    8,   7,   7,   7,   7,   7,   6,   6,   6,   6,   6,   5,   5,   5,   5,   5,
    5,   5,   4,   4,   4,   4,   4,   4,   4,   4,   3,   3,   3,   3,   3,   3,
    3,   3,   3,   3,   3,   2,   2,   2,   2,   2,   2,   2,   2,   2,   2,   2,
    2,   2,   2,   2,   2,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,
    1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,
    1,   1,   1,   1,   1,   1,   1,   1,   0,   0,   0,   0,   0,   0,   0,   0,
    0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
    0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
    0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0
]);

let model = null;
let wasmEx = null;
let wasmMod = null;
const binCache = new Map();
let modelBytes = 0;

let activeJobId = 0;
let pendingJob = null;
let running = false;
let pacingMs = 0;
let pacingTimer = null;
let pacingResolve = null;

function flushPacing() {
  if (pacingTimer) { clearTimeout(pacingTimer); pacingTimer = null; }
  if (pacingResolve) { const r = pacingResolve; pacingResolve = null; r(); }
}

const yieldCh = typeof MessageChannel !== 'undefined' ? new MessageChannel() : null;
function yieldTick() {
  if (pacingMs > 0) {
    return new Promise(r => {
      pacingResolve = r;
      pacingTimer = setTimeout(() => { pacingTimer = null; pacingResolve = null; r(); }, pacingMs);
    });
  }
  if (yieldCh) return new Promise(r => { yieldCh.port1.onmessage = r; yieldCh.port2.postMessage(null); });
  return new Promise(r => setTimeout(r, 0));
}

function parseModel(buf) {
  const dv = new DataView(buf);
  const u8 = new Uint8Array(buf);
  let off = 0;
  const magic = String.fromCharCode(...u8.subarray(0, 7));
  if (magic !== 'PCAT386' || u8[7] !== 0) throw new Error('Invalid PERSIAN.BIN header');
  off = 8;

  const version = dv.getUint32(off, true); off += 4;
  const ddim_steps = dv.getUint32(off, true); off += 4;
  const num_layers = dv.getUint32(off, true); off += 4;
  if (ddim_steps > MAX_STEPS || (num_layers !== 11 && num_layers !== 15) || (version !== 1 && version !== 2)) {
    throw new Error('Unsupported PERSIAN.BIN config');
  }
  let cfg_scale_q8 = 0, flags = 0;
  if (version >= 2) {
    cfg_scale_q8 = dv.getUint32(off, true); off += 4;
    flags = dv.getUint32(off, true); off += 4;
  }
  const sched = [];
  for (let i = 0; i < ddim_steps; i++) {
    sched.push({
      inv_sqrt_a_t: dv.getInt32(off, true),
      sqrt_om_a_t: dv.getInt32(off + 4, true),
      sqrt_a_next: dv.getInt32(off + 8, true),
      sqrt_om_a_next: dv.getInt32(off + 12, true)
    });
    off += 16;
  }
  function readConv3x3(hasTimeData) {
    const in_c = dv.getUint32(off, true); off += 4;
    const out_c = dv.getUint32(off, true); off += 4;
    const has_time = dv.getUint32(off, true); off += 4;
    const has_relu6 = dv.getUint32(off, true); off += 4;
    const scale_q16 = new Int32Array(out_c);
    for (let i = 0; i < out_c; i++) { scale_q16[i] = dv.getInt32(off, true); off += 4; }
    const w_cnt = out_c * in_c * 9;
    const weights = new Int8Array(buf.slice(off, off + w_cnt));
    off += w_cnt;
    const bias = new Int32Array(out_c);
    for (let i = 0; i < out_c; i++) { bias[i] = dv.getInt32(off, true); off += 4; }
    let time_bias = null;
    if (hasTimeData && has_time) {
      const tb_sets = cfg_scale_q8 > 256 ? 2 : 1;
      const tb_cnt = ddim_steps * out_c * tb_sets;
      time_bias = new Int16Array(tb_cnt);
      for (let i = 0; i < tb_cnt; i++) { time_bias[i] = dv.getInt16(off, true); off += 2; }
    }
    return { in_c, out_c, has_time, has_relu6, scale_q16, weights, bias, time_bias };
  }
  const layers = [];
  for (let i = 0; i < num_layers; i++) layers.push(readConv3x3(true));
  const attn = [];
  if (flags & 2) {
    for (let i = 0; i < 4; i++) {
      const in_c = dv.getUint32(off, true); off += 4;
      const out_c = dv.getUint32(off, true); off += 4;
      const scale_q16 = new Int32Array(out_c);
      for (let j = 0; j < out_c; j++) { scale_q16[j] = dv.getInt32(off, true); off += 4; }
      const w_cnt = out_c * in_c;
      const weights = new Int8Array(buf.slice(off, off + w_cnt));
      off += w_cnt;
      const bias = new Int32Array(out_c);
      for (let j = 0; j < out_c; j++) { bias[j] = dv.getInt32(off, true); off += 4; }
      attn.push({ in_c, out_c, scale_q16, weights, bias });
    }
  }
  const sr = [];
  if (flags & 4) {
    for (let i = 0; i < 5; i++) sr.push(readConv3x3(false));
  }
  return { version, ddim_steps, num_layers, cfg_scale_q8, flags, sched, layers, attn, sr };
}

function conv3x3_int8(inp, out, H, W, l, stepIdx, tbOffset, addRes) {
  const in_c = l.in_c, out_c = l.out_c, hw = H * W;
  const weights = l.weights, scale_q16 = l.scale_q16, biasArr = l.bias;
  const has_time = l.has_time, has_relu6 = l.has_relu6, time_bias = l.time_bias;
  for (let oc = 0; oc < out_c; oc++) {
    const scale = scale_q16[oc];
    let bias = biasArr[oc];
    if (has_time) bias += time_bias[(tbOffset + stepIdx) * out_c + oc];
    const w_oc = oc * in_c * 9, out_oc = oc * hw;
    for (let y = 0; y < H; y++) {
      const interiorY = y > 0 && y < H - 1;
      for (let x = 0; x < W; x++) {
        let acc = 0;
        if (interiorY && x > 0 && x < W - 1) {
          const center = y * W + x;
          for (let ic = 0; ic < in_c; ic++) {
            const p = ic * hw + center, w = w_oc + ic * 9;
            acc += inp[p - W - 1] * weights[w] + inp[p - W] * weights[w + 1] + inp[p - W + 1] * weights[w + 2]
                 + inp[p - 1] * weights[w + 3] + inp[p] * weights[w + 4] + inp[p + 1] * weights[w + 5]
                 + inp[p + W - 1] * weights[w + 6] + inp[p + W] * weights[w + 7] + inp[p + W + 1] * weights[w + 8];
          }
        } else {
          for (let ic = 0; ic < in_c; ic++) {
            const in_ic = ic * hw, w_k = w_oc + ic * 9;
            for (let ky = -1; ky <= 1; ky++) {
              const iy = y + ky;
              if (iy >= 0 && iy < H) {
                const row_off = in_ic + iy * W, w_row = w_k + (ky + 1) * 3;
                for (let kx = -1; kx <= 1; kx++) {
                  const ix = x + kx;
                  if (ix >= 0 && ix < W) acc += inp[row_off + ix] * weights[w_row + kx + 1];
                }
              }
            }
          }
        }
        let val = Math.floor((acc * scale) / 65536) + bias;
        if (addRes) val += inp[out_oc + y * W + x];
        if (has_relu6) {
          if (val < 0) val = 0; else if (val > RELU6_MAX) val = RELU6_MAX;
        } else {
          if (val < -32768) val = -32768; else if (val > 32767) val = 32767;
        }
        out[out_oc + y * W + x] = val;
      }
    }
  }
}

function avgpool2x2(inp, out, C, H, W) {
  const H2 = H >> 1, W2 = W >> 1, hw = H * W, hw2 = H2 * W2;
  for (let c = 0; c < C; c++) {
    const src = c * hw, dst = c * hw2;
    for (let y = 0; y < H2; y++) {
      const sy = y << 1;
      for (let x = 0; x < W2; x++) {
        const sx = x << 1;
        out[dst + y * W2 + x] = (inp[src + sy * W + sx] + inp[src + sy * W + sx + 1] + inp[src + (sy + 1) * W + sx] + inp[src + (sy + 1) * W + sx + 1]) >> 2;
      }
    }
  }
}

function upsample2x_nearest(inp, out, C, H, W) {
  const H2 = H << 1, W2 = W << 1, hw = H * W, hw2 = H2 * W2;
  for (let c = 0; c < C; c++) {
    const src = c * hw, dst = c * hw2;
    for (let y = 0; y < H; y++) {
      const dy = y << 1;
      for (let x = 0; x < W; x++) {
        const v = inp[src + y * W + x], dx = x << 1;
        out[dst + dy * W2 + dx] = v; out[dst + dy * W2 + dx + 1] = v;
        out[dst + (dy + 1) * W2 + dx] = v; out[dst + (dy + 1) * W2 + dx + 1] = v;
      }
    }
  }
}

function conv1x1_int8(inp, out, N, l) {
  const in_c = l.in_c, out_c = l.out_c;
  for (let oc = 0; oc < out_c; oc++) {
    const scale = l.scale_q16[oc], bias = l.bias[oc], w_oc = oc * in_c, out_oc = oc * N;
    for (let i = 0; i < N; i++) {
      let acc = 0;
      for (let ic = 0; ic < in_c; ic++) acc += inp[ic * N + i] * l.weights[w_oc + ic];
      let val = Math.floor((acc * scale) / 65536) + bias;
      if (val < -32768) val = -32768; else if (val > 32767) val = 32767;
      out[out_oc + i] = val;
    }
  }
}

function bottleneck_attn_4x4(m, x, tmp_out, C) {
  const c_attn = m.attn[0].out_c;
  const q_buf = new Int16Array(c_attn * 16), k_buf = new Int16Array(c_attn * 16);
  const v_buf = new Int16Array(c_attn * 16), ctx_buf = new Int16Array(c_attn * 16);
  conv1x1_int8(x, q_buf, 16, m.attn[0]);
  conv1x1_int8(x, k_buf, 16, m.attn[1]);
  conv1x1_int8(x, v_buf, 16, m.attn[2]);
  const scores = new Int32Array(16), w = new Int32Array(16), p = new Int32Array(16);
  for (let i = 0; i < 16; i++) {
    let max_s = -2147483647, sum_w = 0;
    for (let j = 0; j < 16; j++) {
      let dot = 0;
      for (let d = 0; d < c_attn; d++) dot += q_buf[d * 16 + i] * k_buf[d * 16 + j];
      scores[j] = dot >> 11;
      if (scores[j] > max_s) max_s = scores[j];
    }
    for (let j = 0; j < 16; j++) {
      const diff = (max_s - scores[j]) >> 3;
      w[j] = diff >= 256 ? 0 : EXP_LUT[diff];
      sum_w += w[j];
    }
    if (sum_w <= 0) sum_w = 1;
    for (let j = 0; j < 16; j++) p[j] = Math.trunc((w[j] * 256) / sum_w);
    for (let d = 0; d < c_attn; d++) {
      let acc = 0;
      for (let j = 0; j < 16; j++) acc += p[j] * v_buf[d * 16 + j];
      let val = acc >> 8;
      if (val < -32768) val = -32768; else if (val > 32767) val = 32767;
      ctx_buf[d * 16 + i] = val;
    }
  }
  conv1x1_int8(ctx_buf, tmp_out, 16, m.attn[3]);
  for (let c = 0; c < C * 16; c++) {
    let val = x[c] + tmp_out[c];
    if (val < 0) val = 0; else if (val > RELU6_MAX) val = RELU6_MAX;
    x[c] = val;
  }
}

function q88ToRgb(buf, size) {
  const hw = size * size, rgb = new Uint8ClampedArray(hw * 3);
  for (let i = 0; i < hw; i++) {
    for (let c = 0; c < 3; c++) {
      let v = ((buf[c * hw + i] + 256) * 255) >> 9;
      if (v < 0) v = 0; else if (v > 255) v = 255;
      rgb[i * 3 + c] = v;
    }
  }
  return rgb;
}

async function runJob(job) {
  const { jobId, seed, classIdx } = job;
  if (!model) return;

  if (wasmEx) {
    const ex = wasmEx;
    const steps = ex.wasm_get_ddim_steps();
    const flags = ex.wasm_get_flags();
    const outSize = ex.wasm_get_out_size();
    const stepSize = ex.wasm_get_step_size ? ex.wasm_get_step_size() : 32;
    const t0 = performance.now();
    let computeMs = 0;
    const s = (seed >>> 0) || 1;
    const cs0 = performance.now();
    const noisePtr = (ex.wasm_start_class && classIdx != null)
      ? ex.wasm_start_class(s, classIdx | 0)
      : ex.wasm_start(s);
    computeMs += performance.now() - cs0;

    const noiseRgb = q88ToRgb(new Int16Array(ex.memory.buffer, noisePtr, 3 * stepSize * stepSize), stepSize);
    self.postMessage({ type: 'step', jobId, step: 0, total: steps, elapsedMs: 0, computeMs: 0, rgb: noiseRgb, size: stepSize }, [noiseRgb.buffer]);

    for (let step = 0; step < steps; step++) {
      await yieldTick();
      if (jobId !== activeJobId) {
        self.postMessage({ type: 'cancelled', jobId });
        return;
      }
      const c0 = performance.now();
      const ptr = ex.wasm_step(step);
      computeMs += performance.now() - c0;
      const rgbStep = q88ToRgb(new Int16Array(ex.memory.buffer, ptr, 3 * stepSize * stepSize), stepSize);
      self.postMessage({
        type: 'step', jobId, step: step + 1, total: steps,
        elapsedMs: Math.round(performance.now() - t0), computeMs: Math.round(computeMs), rgb: rgbStep, size: stepSize
      }, [rgbStep.buffer]);
    }

    await yieldTick();
    if (jobId !== activeJobId) {
      self.postMessage({ type: 'cancelled', jobId });
      return;
    }
    if ((flags & (4 | 32 | 64)) || outSize > stepSize) {
      self.postMessage({ type: 'sr_start', jobId, elapsedMs: Math.round(performance.now() - t0), computeMs: Math.round(computeMs) });
    }
    const c1 = performance.now();
    const outPtr = ex.wasm_finish_sr();
    computeMs += performance.now() - c1;
    if (jobId !== activeJobId) {
      self.postMessage({ type: 'cancelled', jobId });
      return;
    }
    const rgbOut = q88ToRgb(new Int16Array(ex.memory.buffer, outPtr, 3 * outSize * outSize), outSize);
    self.postMessage({
      type: 'done', jobId, size: outSize,
      elapsedMs: Math.round(performance.now() - t0), computeMs: Math.round(computeMs), rgb: rgbOut
    }, [rgbOut.buffer]);
    return;
  }

  /* JS fallback for v1/v2 */
  const m = model;
  const c1 = m.layers[1].out_c, c2 = m.layers[3].out_c, c3 = m.layers[5].out_c, c4 = m.layers[7].out_c;
  const res = m.flags & 1;
  const buf_x = new Int16Array(3 * 32 * 32), buf_eps = new Int16Array(3 * 32 * 32);
  const buf_eps_u = new Int16Array(3 * 32 * 32), buf_x0 = new Int16Array(3 * 32 * 32);
  const buf_s1 = new Int16Array(c1 * 32 * 32), buf_s2 = new Int16Array(c2 * 16 * 16), buf_s3 = new Int16Array(c3 * 8 * 8);
  const maxScratch = Math.max(c4 * 4 * 4, (c2 + c1) * 32 * 32, (m.flags & 4) ? m.sr[0].out_c * 64 * 64 : 0);
  const buf_a = new Int16Array(maxScratch), buf_b = new Int16Array(maxScratch);

  let rng = ((seed >>> 0) || 1) >>> 0;
  function xorshift32() { rng ^= (rng << 13) >>> 0; rng ^= rng >>> 17; rng ^= (rng << 5) >>> 0; return rng >>> 0; }
  for (let i = 0; i < 3 * 32 * 32; i++) {
    let sum = 6;
    for (let k = 0; k < 12; k++) sum += (xorshift32() & 0xFF) - 128;
    buf_x[i] = sum;
  }

  function unetForward(x_in, eps_out, step, tb_offset) {
    if (m.num_layers === 11) {
      conv3x3_int8(x_in, buf_b, 32, 32, m.layers[0], step, tb_offset, 0);
      conv3x3_int8(buf_b, buf_s1, 32, 32, m.layers[1], step, tb_offset, 0);
      avgpool2x2(buf_s1, buf_a, c1, 32, 32);
      conv3x3_int8(buf_a, buf_b, 16, 16, m.layers[2], step, tb_offset, 0);
      conv3x3_int8(buf_b, buf_s2, 16, 16, m.layers[3], step, tb_offset, 0);
      avgpool2x2(buf_s2, buf_a, c2, 16, 16);
      conv3x3_int8(buf_a, buf_b, 8, 8, m.layers[4], step, tb_offset, 0);
      conv3x3_int8(buf_b, buf_a, 8, 8, m.layers[5], step, tb_offset, 0);
      upsample2x_nearest(buf_a, buf_b, c3, 8, 8); buf_b.set(buf_s2, c3 * 16 * 16);
      conv3x3_int8(buf_b, buf_a, 16, 16, m.layers[6], step, tb_offset, 0);
      conv3x3_int8(buf_a, buf_b, 16, 16, m.layers[7], step, tb_offset, 0);
      upsample2x_nearest(buf_b, buf_a, c2, 16, 16); buf_a.set(buf_s1, c2 * 32 * 32);
      conv3x3_int8(buf_a, buf_b, 32, 32, m.layers[8], step, tb_offset, 0);
      conv3x3_int8(buf_b, buf_a, 32, 32, m.layers[9], step, tb_offset, 0);
      conv3x3_int8(buf_a, eps_out, 32, 32, m.layers[10], step, tb_offset, 0);
      return;
    }
    conv3x3_int8(x_in, buf_b, 32, 32, m.layers[0], step, tb_offset, 0);
    conv3x3_int8(buf_b, buf_s1, 32, 32, m.layers[1], step, tb_offset, res);
    avgpool2x2(buf_s1, buf_a, c1, 32, 32);
    conv3x3_int8(buf_a, buf_b, 16, 16, m.layers[2], step, tb_offset, 0);
    conv3x3_int8(buf_b, buf_s2, 16, 16, m.layers[3], step, tb_offset, res);
    avgpool2x2(buf_s2, buf_a, c2, 16, 16);
    conv3x3_int8(buf_a, buf_b, 8, 8, m.layers[4], step, tb_offset, 0);
    conv3x3_int8(buf_b, buf_s3, 8, 8, m.layers[5], step, tb_offset, res);
    avgpool2x2(buf_s3, buf_a, c3, 8, 8);
    conv3x3_int8(buf_a, buf_b, 4, 4, m.layers[6], step, tb_offset, 0);
    conv3x3_int8(buf_b, buf_a, 4, 4, m.layers[7], step, tb_offset, res);
    if (m.flags & 2) bottleneck_attn_4x4(m, buf_a, buf_b, c4);
    upsample2x_nearest(buf_a, buf_b, c4, 4, 4); buf_b.set(buf_s3, c4 * 8 * 8);
    conv3x3_int8(buf_b, buf_a, 8, 8, m.layers[8], step, tb_offset, 0);
    conv3x3_int8(buf_a, buf_b, 8, 8, m.layers[9], step, tb_offset, res);
    upsample2x_nearest(buf_b, buf_a, c3, 8, 8); buf_a.set(buf_s2, c3 * 16 * 16);
    conv3x3_int8(buf_a, buf_b, 16, 16, m.layers[10], step, tb_offset, 0);
    conv3x3_int8(buf_b, buf_a, 16, 16, m.layers[11], step, tb_offset, res);
    upsample2x_nearest(buf_a, buf_b, c2, 16, 16); buf_b.set(buf_s1, c2 * 32 * 32);
    conv3x3_int8(buf_b, buf_a, 32, 32, m.layers[12], step, tb_offset, 0);
    conv3x3_int8(buf_a, buf_b, 32, 32, m.layers[13], step, tb_offset, res);
    conv3x3_int8(buf_b, eps_out, 32, 32, m.layers[14], step, tb_offset, 0);
  }

  const t0 = performance.now();
  for (let step = 0; step < m.ddim_steps; step++) {
    await yieldTick();
    if (jobId !== activeJobId) {
      self.postMessage({ type: 'cancelled', jobId });
      return;
    }
    unetForward(buf_x, buf_eps, step, 0);
    if (m.cfg_scale_q8 > 256) {
      unetForward(buf_x, buf_eps_u, step, m.ddim_steps);
      for (let i = 0; i < 3 * 32 * 32; i++) {
        let v = buf_eps_u[i] + ((m.cfg_scale_q8 * (buf_eps[i] - buf_eps_u[i])) >> 8);
        buf_eps[i] = v < -32768 ? -32768 : (v > 32767 ? 32767 : v);
      }
    }
    const s = m.sched[step], is_last = step === m.ddim_steps - 1;
    for (let i = 0; i < 3 * 32 * 32; i++) {
      const xv = buf_x[i], ev = buf_eps[i];
      const num = xv - Math.floor((s.sqrt_om_a_t * ev) / 65536);
      let x0 = Math.floor((num * s.inv_sqrt_a_t) / 65536);
      if (x0 < -Q8_ONE) x0 = -Q8_ONE; else if (x0 > Q8_ONE) x0 = Q8_ONE;
      buf_x0[i] = x0;
      if (is_last) buf_x[i] = x0;
      else {
        let xn = Math.floor((s.sqrt_a_next * x0 + s.sqrt_om_a_next * ev) / 65536);
        buf_x[i] = xn < -32768 ? -32768 : (xn > 32767 ? 32767 : xn);
      }
    }
    const rgb32 = q88ToRgb(buf_x0, 32);
    self.postMessage({ type: 'step', jobId, step: step + 1, total: m.ddim_steps, elapsedMs: Math.round(performance.now() - t0), rgb: rgb32, size: 32 }, [rgb32.buffer]);
  }
  const rgb32 = q88ToRgb(buf_x, 32);
  self.postMessage({ type: 'done', jobId, size: 32, elapsedMs: Math.round(performance.now() - t0), rgb: rgb32 }, [rgb32.buffer]);
}

async function drainQueue() {
  running = true;
  while (pendingJob) {
    const job = pendingJob;
    pendingJob = null;
    if (job.jobId === activeJobId) await runJob(job);
  }
  running = false;
}

self.onmessage = async (e) => {
  const msg = e.data;
  if (msg.type === 'set_pacing') {
    pacingMs = Math.max(0, Number(msg.ms) || 0);
    flushPacing();
    return;
  }
  if (msg.type === 'cancel') {
    activeJobId++;
    pendingJob = null;
    flushPacing();
    return;
  }
  if (msg.type === 'load') {
    activeJobId++;
    pendingJob = null;
    flushPacing();
    try {
      const url = msg.url || 'PERSIAN.BIN';
      let buf = binCache.get(url);
      if (!buf) {
        const res = await fetch(url);
        if (!res.ok) throw new Error('HTTP ' + res.status);
        buf = await res.arrayBuffer();
        binCache.set(url, buf);
      }
      modelBytes = buf.byteLength;
      const dv = new DataView(buf);
      const binVer = dv.getUint32(8, true);

      let wasmReady = false;
      try {
        if (!wasmEx) {
          if (!wasmMod) {
            const wRes = await fetch('persian386.wasm?v=4');
            if (wRes.ok) wasmMod = await WebAssembly.compile(await wRes.arrayBuffer());
          }
          if (wasmMod) wasmEx = (await WebAssembly.instantiate(wasmMod)).exports;
        }
        if (wasmEx) {
          const ptr = wasmEx.wasm_get_bin_buf();
          new Uint8Array(wasmEx.memory.buffer, ptr, modelBytes).set(new Uint8Array(buf));
          wasmReady = wasmEx.wasm_init_model(modelBytes) === 0;
        }
      } catch (_) {
        wasmReady = false;
      }

      if (binVer >= 3) {
        if (!wasmReady) throw new Error('PERSIAN.BIN v' + binVer + ' requires WebAssembly');
        const numClasses = wasmEx.wasm_get_num_classes ? wasmEx.wasm_get_num_classes() : 3;
        model = {
          version: binVer,
          ddim_steps: wasmEx.wasm_get_ddim_steps(),
          flags: wasmEx.wasm_get_flags(),
          cfg_scale_q8: wasmEx.wasm_get_cfg_q8()
        };
        self.postMessage({
          type: 'loaded', loadId: msg.loadId, url, binVer, bytes: modelBytes,
          ddim_steps: model.ddim_steps, flags: model.flags, cfg_scale_q8: model.cfg_scale_q8,
          step_size: wasmEx.wasm_get_step_size ? wasmEx.wasm_get_step_size() : 32,
          out_size: wasmEx.wasm_get_out_size(),
          num_classes: numClasses,
          coat_cond: numClasses > 3,
          channels: ['v' + binVer],
          wasm: true
        });
        return;
      }

      model = parseModel(buf);
      const ch = model.num_layers === 11
        ? [model.layers[1].out_c, model.layers[3].out_c, model.layers[5].out_c]
        : [model.layers[1].out_c, model.layers[3].out_c, model.layers[5].out_c, model.layers[7].out_c];
      const numClasses = wasmReady && wasmEx.wasm_get_num_classes ? wasmEx.wasm_get_num_classes() : 3;
      self.postMessage({
        type: 'loaded', loadId: msg.loadId, url, binVer, bytes: modelBytes,
        ddim_steps: model.ddim_steps, flags: model.flags, cfg_scale_q8: model.cfg_scale_q8,
        step_size: wasmReady && wasmEx.wasm_get_step_size ? wasmEx.wasm_get_step_size() : 32,
        out_size: wasmReady ? wasmEx.wasm_get_out_size() : ((model.flags & (4 | 64)) ? 64 : 32),
        num_classes: numClasses,
        coat_cond: numClasses > 3,
        channels: ch,
        wasm: wasmReady
      });
    } catch (err) {
      self.postMessage({ type: 'error', loadId: msg.loadId, error: err.message });
    }
    return;
  }
  if (msg.type === 'generate') {
    activeJobId = msg.jobId || (activeJobId + 1);
    pendingJob = { jobId: activeJobId, seed: msg.seed, classIdx: msg.classIdx };
    flushPacing();
    if (!running) drainQueue();
  }
};
