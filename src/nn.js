// A small multilayer perceptron with tanh hidden layers and a linear output, plus Adam.

export function makeRng(seed = (Math.random() * 2 ** 32) >>> 0) {
  let a = seed >>> 0;
  const rng = () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  return rng;
}

const gaussian = (rng) => Math.sqrt(-2 * Math.log(1 - rng())) * Math.cos(2 * Math.PI * rng());

export class MLP {
  constructor(sizes, rng = makeRng(), outGain = 1) {
    this.sizes = sizes;
    let n = 0;
    this.layers = [];
    for (let l = 0; l < sizes.length - 1; l++) {
      const nin = sizes[l], nout = sizes[l + 1];
      this.layers.push({ nin, nout, w: n, b: n + nin * nout });
      n += nin * nout + nout;
    }
    this.params = new Float32Array(n);
    this.grads = new Float32Array(n);
    this.acts = sizes.map((s) => new Float32Array(s));
    this.deltas = sizes.map((s) => new Float32Array(s));
    this.layers.forEach((L, l) => {
      const std = (l === this.layers.length - 1 ? outGain : 1.4) / Math.sqrt(L.nin);
      for (let i = 0; i < L.nin * L.nout; i++) this.params[L.w + i] = gaussian(rng) * std;
    });
  }

  // Reads one input vector from x at offset `at`; returns the (reused) output array.
  forward(x, at = 0) {
    const input = this.acts[0];
    for (let i = 0; i < input.length; i++) input[i] = x[at + i];
    const p = this.params, last = this.layers.length - 1;
    for (let l = 0; l <= last; l++) {
      const { nin, nout, w, b } = this.layers[l];
      const a = this.acts[l], out = this.acts[l + 1], n4 = nin & ~3;
      for (let o = 0; o < nout; o++) {
        const row = w + o * nin;
        let s0 = 0, s1 = 0, s2 = 0, s3 = 0, i = 0;
        for (; i < n4; i += 4) {
          s0 += p[row + i] * a[i];
          s1 += p[row + i + 1] * a[i + 1];
          s2 += p[row + i + 2] * a[i + 2];
          s3 += p[row + i + 3] * a[i + 3];
        }
        for (; i < nin; i++) s0 += p[row + i] * a[i];
        const z = s0 + s1 + s2 + s3 + p[b + o];
        out[o] = l === last ? z : Math.tanh(z);
      }
    }
    return this.acts[last + 1];
  }

  // Accumulates gradients for the most recent forward pass, given dLoss/dOutput.
  backward(dOut) {
    const p = this.params, g = this.grads;
    let delta = dOut;
    for (let l = this.layers.length - 1; l >= 0; l--) {
      const { nin, nout, w, b } = this.layers[l];
      const a = this.acts[l], prev = this.deltas[l];
      if (l > 0) prev.fill(0);
      for (let o = 0; o < nout; o++) {
        const d = delta[o], row = w + o * nin;
        if (d === 0) continue;
        g[b + o] += d;
        for (let i = 0; i < nin; i++) g[row + i] += d * a[i];
        if (l > 0) for (let i = 0; i < nin; i++) prev[i] += d * p[row + i];
      }
      if (l > 0) for (let i = 0; i < nin; i++) prev[i] *= 1 - a[i] * a[i];
      delta = prev;
    }
  }
}

export class Adam {
  constructor(net) {
    this.net = net;
    this.m = new Float32Array(net.params.length);
    this.v = new Float32Array(net.params.length);
    this.t = 0;
  }

  // Applies one update from the accumulated gradients (scaled by `scale`), then clears them.
  step(lr, scale = 1, maxNorm = 0.5) {
    const { params, grads } = this.net, { m, v } = this;
    let norm = 0;
    for (let i = 0; i < grads.length; i++) norm += grads[i] * grads[i];
    norm = Math.sqrt(norm) * scale;
    const k = scale * (norm > maxNorm ? maxNorm / norm : 1);
    this.t++;
    const rate = (lr * Math.sqrt(1 - 0.999 ** this.t)) / (1 - 0.9 ** this.t);
    for (let i = 0; i < grads.length; i++) {
      const g = grads[i] * k;
      m[i] += 0.1 * (g - m[i]);
      v[i] += 0.001 * (g * g - v[i]);
      params[i] -= (rate * m[i]) / (Math.sqrt(v[i]) + 1e-5);
    }
    grads.fill(0);
  }
}

export function softmax(logits, out) {
  let max = -Infinity, sum = 0;
  for (let i = 0; i < logits.length; i++) if (logits[i] > max) max = logits[i];
  for (let i = 0; i < logits.length; i++) sum += out[i] = Math.exp(logits[i] - max);
  for (let i = 0; i < logits.length; i++) out[i] /= sum;
  return out;
}

export function sampleFrom(probs, rng) {
  let r = rng();
  for (let i = 0; i < probs.length; i++) if ((r -= probs[i]) <= 0) return i;
  return probs.length - 1;
}

export function argmax(a) {
  let best = 0;
  for (let i = 1; i < a.length; i++) if (a[i] > a[best]) best = i;
  return best;
}
