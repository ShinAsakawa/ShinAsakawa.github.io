/* hemi_neglect_core.js -- pure-JS port of params.py / model.py / stimuli.py / scoring.py / run.py
 * (the forward-simulation path only; calibrate.py's fitting loop is NOT ported).
 * No DOM dependency: this file can be loaded in a browser <script> tag, or tested
 * standalone with any JS engine (it was validated against the Python reference
 * implementation using `osascript -l JavaScript`, since this project's dev machine
 * has no Node.js installed).
 *
 * Coordinate convention (identical to the Python version):
 *   x in [-1,+1]  (-1 = far left = contralesional for a right-hemisphere lesion)
 *   y in [-0.62,+0.62]
 */
(function (global) {
  "use strict";

  // ------------------------------------------------------------------
  // seeded RNG (NOT bit-identical to numpy's PCG64 -- a different but
  // equally-valid pseudo-random stream; stimulus layouts and accumulator
  // noise will differ in their exact draws from the Python version, but
  // the aggregate statistics are the same by construction of the model).
  // ------------------------------------------------------------------
  function makeRng(seed) {
    let a = (seed >>> 0) || 0;
    function next() {
      a |= 0;
      a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    }
    let spare = null;
    return {
      uniform(lo, hi) {
        if (lo === undefined) { lo = 0; hi = 1; }
        return lo + (hi - lo) * next();
      },
      normal() {
        // Box-Muller, cached spare value (same statistical behaviour as
        // numpy's default_rng().standard_normal()).
        if (spare !== null) { const v = spare; spare = null; return v; }
        let u1 = next(); if (u1 < 1e-12) u1 = 1e-12;
        const u2 = next();
        const r = Math.sqrt(-2.0 * Math.log(u1));
        const theta = 2.0 * Math.PI * u2;
        spare = r * Math.sin(theta);
        return r * Math.cos(theta);
      },
    };
  }

  function sigmoid(z) { return 1.0 / (1.0 + Math.exp(-z)); }
  function clip(v, lo, hi) { return v < lo ? lo : v > hi ? hi : v; }
  function linspace(a, b, n) {
    const out = new Float64Array(n);
    if (n === 1) { out[0] = a; return out; }
    const step = (b - a) / (n - 1);
    for (let i = 0; i < n; i++) out[i] = a + step * i;
    return out;
  }

  // ------------------------------------------------------------------
  // Params (dataclass equivalent) + presets  [params.py]
  // ------------------------------------------------------------------
  const DEFAULT_PARAMS = {
    nx: 201, ny: 101, x_half: 1.0, y_half: 0.62,
    rho_bu_L: 1.0, rho_bu_R: 1.0, rho_td_L: 1.0, rho_td_R: 1.0,
    rho_tpj_L: 1.0, rho_tpj_R: 1.0, rho_gate_L: 1.0, rho_gate_R: 1.0,
    w_callosal: 0.55, hemi_out_exp: 1.7, lc: 1.0,
    arousal_base: 0.55, arousal_slope: 0.55,
    lambda_ecc: 1.4, beta_hemi: 0.16, ipsi_floor: 0.08,
    norm_sigma: 0.05, norm_kmax: 0.35, n_field_iter: 4,
    fmatch_floor: 0.18, fmatch_eps: 0.15,
    w_ior: 2.2, a_ior: 2.4, sigma_ior: 0.070, tau_ior: 9.0,
    k_acc: 1.6, leak_acc: 0.35, theta_sacc: 1.0, dt_acc: 0.02,
    max_inner: 400, noise_acc: 0.012, reset_frac: 0.85,
    r_mark: 0.06, theta_mark: 0.30, max_saccades: 140, patience: 3,
    min_saccades: 10, give_up_frac: 0.46,
    fix_bias_gain: 0.42, beta_hemi_line: 0.45, k_periph: 1.0,
    delta_motor: 0.14, c_crossover: 0.0, L_ref: 0.80,
    seed: 0,
  };

  function newParams(overrides) {
    return Object.assign({}, DEFAULT_PARAMS, overrides || {});
  }
  function copyWith(p, overrides) { return Object.assign({}, p, overrides || {}); }
  function gainArousal(p) { return p.arousal_base + p.arousal_slope * p.lc; }

  function healthy() {
    return newParams({ rho_bu_R: 1.03, rho_td_R: 1.02, rho_bu_L: 1.00, rho_td_L: 1.00 });
  }
  function lesion(level) {
    const table = {
      mild: { rho_bu_R: 0.82, rho_td_R: 0.82, rho_tpj_R: 0.68, rho_gate_R: 0.88, lc: 0.95 },
      moderate: { rho_bu_R: 0.60, rho_td_R: 0.58, rho_tpj_R: 0.46, rho_gate_R: 0.68, lc: 0.87 },
      severe: { rho_bu_R: 0.36, rho_td_R: 0.32, rho_tpj_R: 0.26, rho_gate_R: 0.44, lc: 0.74 },
    };
    return copyWith(healthy(), table[level]);
  }
  function lesionPerceptual() {
    return copyWith(healthy(), { rho_bu_R: 0.40, rho_td_R: 0.42, rho_tpj_R: 0.55, rho_gate_R: 0.92, lc: 0.9 });
  }
  function lesionPremotor() {
    return copyWith(healthy(), { rho_bu_R: 0.90, rho_td_R: 0.90, rho_tpj_R: 0.80, rho_gate_R: 0.33, lc: 0.95 });
  }
  function lesionDisengage() {
    return copyWith(healthy(), { rho_bu_R: 0.80, rho_td_R: 0.80, rho_tpj_R: 0.22, rho_gate_R: 0.85, lc: 0.9 });
  }
  const PRESETS = {
    healthy: healthy,
    mild: () => lesion("mild"),
    moderate: () => lesion("moderate"),
    severe: () => lesion("severe"),
    perceptual: lesionPerceptual,
    premotor: lesionPremotor,
    disengage: lesionDisengage,
  };
  const PRESET_ORDER = ["healthy", "mild", "moderate", "severe", "perceptual", "premotor", "disengage"];

  // ------------------------------------------------------------------
  // NeglectModel  [model.py]
  // ------------------------------------------------------------------
  function makeModel(p) {
    const nx = p.nx, ny = p.ny;
    const xs = linspace(-p.x_half, p.x_half, nx);
    const ys = linspace(-p.y_half, p.y_half, ny);
    const rng = makeRng(p.seed);

    function mirrorX(field) {
      const out = new Float64Array(nx * ny);
      for (let iy = 0; iy < ny; iy++) {
        const base = iy * nx;
        for (let ix = 0; ix < nx; ix++) out[base + ix] = field[base + (nx - 1 - ix)];
      }
      return out;
    }

    function hemifieldWeights(fx) {
      const wL = new Float64Array(nx), wR = new Float64Array(nx);
      for (let ix = 0; ix < nx; ix++) {
        const rx = xs[ix] - fx;
        wR[ix] = p.ipsi_floor + (1.0 - p.ipsi_floor) * sigmoid(-rx / p.beta_hemi);
        wL[ix] = p.ipsi_floor + (1.0 - p.ipsi_floor) * sigmoid(rx / p.beta_hemi);
      }
      return { wL, wR };
    }

    // items: [{x,y,sigma,amp,match}]
    function salience(items, fx, fy) {
      const Sbu = new Float64Array(nx * ny), Std = new Float64Array(nx * ny);
      for (const it of items) {
        const ix0 = it.x, iy0 = it.y, amp = it.amp;
        const ex = ix0 - fx, ey = iy0 - fy;
        const r = Math.hypot(ex, ey);
        const ecc = (amp * 1.0) / (1.0 + (r / p.lambda_ecc) * (r / p.lambda_ecc));
        const match = it.match === undefined ? 1.0 : it.match;
        const matchEcc = match * ecc;
        const twoSig2 = 2.0 * it.sigma * it.sigma;
        for (let iy = 0; iy < ny; iy++) {
          const dy2 = (ys[iy] - iy0) * (ys[iy] - iy0);
          const base = iy * nx;
          for (let ix = 0; ix < nx; ix++) {
            const dx2 = (xs[ix] - ix0) * (xs[ix] - ix0);
            const g = Math.exp(-(dx2 + dy2) / twoSig2);
            Sbu[base + ix] += ecc * g;
            Std[base + ix] += matchEcc * g;
          }
        }
      }
      return { Sbu, Std };
    }

    function priority(Sbu, Std, IOR, fx, prev) {
      const { wL, wR } = hemifieldWeights(fx);
      const g = gainArousal(p);
      const floorL = 1.0 - Math.min(p.rho_td_L, 1.0) * (1.0 - p.fmatch_floor);
      const floorR = 1.0 - Math.min(p.rho_td_R, 1.0) * (1.0 - p.fmatch_floor);
      const N = nx * ny;
      let PL = prev ? prev.PL.slice() : new Float64Array(N);
      let PR = prev ? prev.PR.slice() : new Float64Array(N);
      const RL = new Float64Array(N), RR = new Float64Array(N);
      const rhoBuL = p.rho_bu_L, rhoTdL = p.rho_td_L, rhoBuR = p.rho_bu_R, rhoTdR = p.rho_td_R;
      const wIor = p.w_ior, wCallosal = p.w_callosal, fmatchEps = p.fmatch_eps;
      for (let iter = 0; iter < p.n_field_iter; iter++) {
        let sum = 0.0, maxv = 0.0;
        for (let iy = 0; iy < ny; iy++) {
          const base = iy * nx;
          const mirBase = base + nx - 1;
          for (let ix = 0; ix < nx; ix++) {
            const idx = base + ix;
            const midx = mirBase - ix;           // mirror about x=0 within this row
            const Mnorm = clip(Std[idx] / (Sbu[idx] + fmatchEps), 0.0, 1.0);
            const fmodL = floorL + (1.0 - floorL) * Mnorm;
            const fmodR = floorR + (1.0 - floorR) * Mnorm;
            let rl = (rhoBuL * wL[ix] * Sbu[idx] + rhoTdL * wL[ix] * Std[idx]) * fmodL
              - wIor * IOR[idx] - wCallosal * PR[midx];
            let rr = (rhoBuR * wR[ix] * Sbu[idx] + rhoTdR * wR[ix] * Std[idx]) * fmodR
              - wIor * IOR[idx] - wCallosal * PL[midx];
            if (rl < 0) rl = 0;
            if (rr < 0) rr = 0;
            RL[idx] = rl; RR[idx] = rr;
            const s = rl + rr;
            sum += s;
            if (s > maxv) maxv = s;
          }
        }
        const mean = sum / N;
        const denom = p.norm_sigma * p.norm_sigma + mean + p.norm_kmax * maxv;
        for (let idx = 0; idx < N; idx++) {
          PL[idx] = g * RL[idx] / denom;
          PR[idx] = g * RR[idx] / denom;
        }
      }
      const hemiOutL = Math.pow(0.5 * (p.rho_bu_L + p.rho_td_L), p.hemi_out_exp);
      const hemiOutR = Math.pow(0.5 * (p.rho_bu_R + p.rho_td_R), p.hemi_out_exp);
      const P = new Float64Array(N);
      for (let idx = 0; idx < N; idx++) {
        PL[idx] *= hemiOutL;
        PR[idx] *= hemiOutR;
        P[idx] = PL[idx] + PR[idx];
      }
      return { P, PL, PR };
    }

    function gateField(fx) {
      const b = 0.10;
      const gate = new Float64Array(nx);
      for (let ix = 0; ix < nx; ix++) {
        const ego = sigmoid(-xs[ix] / b);
        const ret = sigmoid(-(xs[ix] - fx) / b);
        const leftFrac = 0.75 * ego + 0.25 * ret;
        gate[ix] = p.rho_gate_L * (1.0 - leftFrac) + p.rho_gate_R * leftFrac;
      }
      return gate;
    }

    // ---- star cancellation: one full search episode --------------------
    // A generator so the browser UI can yield control between saccades
    // (otherwise a single run can block the main thread for many seconds).
    function* runSearchGen(items, targets, f0) {
      f0 = f0 || [0.0, 0.0];
      let fx = f0[0], fy = f0[1];
      const N = nx * ny;
      let IOR = new Float64Array(N);
      let done = new Float64Array(N).fill(1.0);
      let a = new Float64Array(N);
      let prev = null;
      const marked = [];
      const targetXY = targets.map((t) => [t.x, t.y]);
      const fixations = [];
      let tNow = 0.0;
      let p0max = null;
      let lastFindStep = -1;

      for (let step = 0; step < p.max_saccades; step++) {
        const { Sbu, Std } = salience(items, fx, fy);
        const pr = priority(Sbu, Std, IOR, fx, prev);
        prev = { PL: pr.PL, PR: pr.PR };
        const P = pr.P;
        for (let idx = 0; idx < N; idx++) P[idx] *= done[idx];

        if (p0max === null) {
          let m = 1e-3;
          for (let ix = 0; ix < nx; ix++) {
            if (xs[ix] < 0.0) continue;
            for (let iy = 0; iy < ny; iy++) {
              const v = P[iy * nx + ix];
              if (v > m) m = v;
            }
          }
          p0max = m;
        }
        const gate = gateField(fx);
        const drive = new Float64Array(N);
        for (let iy = 0; iy < ny; iy++) {
          const base = iy * nx;
          for (let ix = 0; ix < nx; ix++) {
            const idx = base + ix;
            const pv = P[idx] > 0 ? P[idx] : 0;
            drive[idx] = pv * gate[ix];
          }
        }

        for (let idx = 0; idx < N; idx++) a[idx] *= 0.04;
        let inner = 0;
        const gAr = gainArousal(p);
        const noiseScale = p.noise_acc * Math.sqrt(p.dt_acc);
        const dtAcc = p.dt_acc, kAcc = p.k_acc, leakAcc = p.leak_acc, maxInner = p.max_inner, thetaSacc = p.theta_sacc;
        const kDriveGAr = kAcc * gAr;
        let aMax = 0.0;
        while (inner < maxInner) {
          aMax = 0.0;
          for (let idx = 0; idx < N; idx++) {
            let v = a[idx] + dtAcc * (kDriveGAr * drive[idx] - leakAcc * a[idx]);
            v += noiseScale * rng.normal();
            if (v < 0) v = 0;
            a[idx] = v;
            if (v > aMax) aMax = v;
          }
          inner += 1;
          if (aMax >= p.theta_sacc) break;
        }

        let bestIdx = 0, bestV = -Infinity;
        for (let idx = 0; idx < N; idx++) { if (a[idx] > bestV) { bestV = a[idx]; bestIdx = idx; } }
        const ix0 = bestIdx % nx, iy0 = Math.floor(bestIdx / nx);
        const xStar = xs[ix0], yStar = ys[iy0];

        const movingLeft = (xStar - fx) < -1e-6;
        const rhoGateDir = movingLeft ? p.rho_gate_R : p.rho_gate_L;
        const rhoTpjDir = movingLeft ? p.rho_tpj_R : p.rho_tpj_L;

        const dwell = 0.16 + 0.34 / Math.max(1e-3, rhoTpjDir * gAr);
        tNow += 0.04 + inner * p.dt_acc + dwell;

        const decay = Math.exp(-1.0 / p.tau_ior);
        for (let idx = 0; idx < N; idx++) IOR[idx] *= decay;
        for (const [cx, cy] of [[fx, fy], [xStar, yStar]]) {
          for (let iy = 0; iy < ny; iy++) {
            const dy2 = (ys[iy] - cy) * (ys[iy] - cy);
            const base = iy * nx;
            for (let ix = 0; ix < nx; ix++) {
              const dx2 = (xs[ix] - cx) * (xs[ix] - cx);
              IOR[base + ix] += p.a_ior * Math.exp(-(dx2 + dy2) / (2.0 * p.sigma_ior * p.sigma_ior));
            }
          }
        }

        fx = xStar; fy = yStar;

        let markedId = -1;
        if (targetXY.length) {
          let j = 0, dmin = Infinity;
          for (let k = 0; k < targetXY.length; k++) {
            const d = Math.hypot(targetXY[k][0] - fx, targetXY[k][1] - fy);
            if (d < dmin) { dmin = d; j = k; }
          }
          if (dmin <= p.r_mark) {
            const go = rhoGateDir * (aMax / p.theta_sacc) * (targets[j].match === undefined ? 1.0 : targets[j].match);
            if (marked.indexOf(j) !== -1) {
              markedId = -2;
            } else if (go >= p.theta_mark) {
              marked.push(j);
              markedId = j;
              lastFindStep = step;
              const sig2 = 2.0 * (1.4 * p.sigma_ior) * (1.4 * p.sigma_ior);
              for (let iy = 0; iy < ny; iy++) {
                const dy2 = (ys[iy] - fy) * (ys[iy] - fy);
                const base = iy * nx;
                for (let ix = 0; ix < nx; ix++) {
                  const dx2 = (xs[ix] - fx) * (xs[ix] - fx);
                  done[base + ix] *= 1.0 - Math.exp(-(dx2 + dy2) / sig2);
                }
              }
            }
          }
        }

        fixations.push([fx, fy, tNow, markedId]);
        yield { step, maxSteps: p.max_saccades, nCancelled: marked.length, nTargets: targets.length };

        if (marked.length === targets.length) break;
        if (step + 1 >= p.min_saccades) {
          let remMax = 0.0;
          for (let idx = 0; idx < N; idx++) {
            const pv = P[idx] > 0 ? P[idx] : 0;
            const v = pv * done[idx];
            if (v > remMax) remMax = v;
          }
          const stale = step - lastFindStep;
          if (remMax < p.give_up_frac * p0max && stale >= p.patience) break;
          if (stale >= p.patience + 8) break;
        }
      }

      return { fixations, marked, nx, ny, xs, ys, P_final: prev ? addFields(prev.PL, prev.PR) : new Float64Array(N) };
    }

    // drain the generator synchronously (used for testing and for the
    // non-interactive demo-table code path)
    function runSearch(items, targets, f0) {
      const gen = runSearchGen(items, targets, f0);
      let r = gen.next();
      while (!r.done) r = gen.next();
      return r.value;
    }

    // drive the generator a few saccades at a time via setTimeout(0), so the
    // browser can repaint a progress indicator instead of freezing the tab.
    function runSearchAsync(items, targets, f0, onProgress, chunk) {
      chunk = chunk || 4;
      return new Promise((resolve) => {
        const gen = runSearchGen(items, targets, f0);
        function step() {
          let r;
          for (let i = 0; i < chunk; i++) {
            r = gen.next();
            if (r.done) { resolve(r.value); return; }
          }
          if (onProgress) onProgress(r.value);
          setTimeout(step, 0);
        }
        step();
      });
    }

    function addFields(a, b) {
      const out = new Float64Array(a.length);
      for (let i = 0; i < a.length; i++) out[i] = a[i] + b[i];
      return out;
    }

    // ---- line bisection (closed-form, no grid / no RNG) ----------------
    function effectiveHemistrength() {
      const sRH = p.rho_bu_R + p.rho_td_R;
      const sLH = p.rho_bu_L + p.rho_td_L;
      const sRHeff = (sRH * sRH) / (sRH + p.w_callosal * sLH);
      const sLHeff = (sLH * sLH) / (sLH + p.w_callosal * sRH);
      return { sRHeff, sLHeff };
    }

    function representationProfile(xr, fxHab) {
      const { sRHeff, sLHeff } = effectiveHemistrength();
      const b = p.beta_hemi_line;
      const ratio = sRHeff / Math.max(sLHeff, 1e-6);
      const rep = new Float64Array(xr.length);
      for (let i = 0; i < xr.length; i++) {
        const rx = xr[i] - fxHab;
        const base = sLHeff * sigmoid(rx / b) + sRHeff * sigmoid(-rx / b);
        const comp = rx >= 0.0 ? 1.0 : Math.exp(-p.k_periph * (1.0 - ratio) * (-rx));
        rep[i] = base * comp;
      }
      return { rep, sRHeff, sLHeff, ratio };
    }

    function habitualFixationX() {
      const { sRHeff, sLHeff } = effectiveHemistrength();
      const bias = (sLHeff - sRHeff) / (sLHeff + sRHeff);
      return p.fix_bias_gain * bias;
    }

    function runBisectionLine(xLeft, xRight, y0, fxHab) {
      const xc = 0.5 * (xLeft + xRight);
      const half = 0.5 * (xRight - xLeft);
      const L = xRight - xLeft;
      const n = 401;
      const xr = linspace(xLeft, xRight, n);
      const { rep, sRHeff, sLHeff } = representationProfile(xr, fxHab);
      for (let i = 0; i < n; i++) if (rep[i] < 1e-9) rep[i] = 1e-9;
      const c = new Float64Array(n);
      let running = 0.0;
      for (let i = 0; i < n; i++) { running += rep[i]; c[i] = running; }
      const total = c[n - 1];
      for (let i = 0; i < n; i++) c[i] /= total;
      // np.interp(0.5, c, xr): c is increasing; find bracketing indices
      let bPerc = xr[0];
      if (0.5 <= c[0]) bPerc = xr[0];
      else if (0.5 >= c[n - 1]) bPerc = xr[n - 1];
      else {
        for (let i = 1; i < n; i++) {
          if (c[i] >= 0.5) {
            const t = (0.5 - c[i - 1]) / (c[i] - c[i - 1]);
            bPerc = xr[i - 1] + t * (xr[i] - xr[i - 1]);
            break;
          }
        }
      }
      const motor = p.delta_motor * (1.0 - p.rho_gate_R) * half;
      const crossover = p.c_crossover * (p.L_ref - L);
      const bMark = bPerc + motor - crossover;
      const dev = bMark - xc;
      const pct = (100.0 * dev) / half;
      return {
        x_left: xLeft, x_right: xRight, y: y0,
        true_center: xc, b_perc: bPerc, b_mark: bMark,
        dev, pct_dev: pct, sRH_eff: sRHeff, sLH_eff: sLHeff,
      };
    }

    function runBisection(lines) {
      const fxHab = habitualFixationX();
      const results = lines.map((ln) => runBisectionLine(ln.x_left, ln.x_right, ln.y, fxHab));
      return { fixation: [fxHab, 0.0], lines: results };
    }

    return {
      p, xs, ys, nx, ny, rng,
      salience, priority, gateField, runSearch, runSearchGen, runSearchAsync,
      effectiveHemistrength, representationProfile, habitualFixationX,
      runBisectionLine, runBisection,
    };
  }

  // ------------------------------------------------------------------
  // stimuli.py
  // ------------------------------------------------------------------
  function bitLineBisection(length) {
    length = length === undefined ? 0.80 : length;
    const half = length / 2.0;
    const centres = [[-0.22, 0.34], [0.06, 0.00], [-0.14, -0.34]];
    const lines = [], displayItems = [];
    for (const [cx, cy] of centres) {
      let xl = cx - half, xr = cx + half;
      xl = Math.max(xl, -0.98);
      xr = Math.min(xr, 0.98);
      lines.push({ x_left: xl, x_right: xr, y: cy });
      for (let k = 0; k < 4; k++) {
        const t = 0.15 + (k * (0.85 - 0.15)) / 3;
        displayItems.push({ x: xl + t * (xr - xl), y: cy, sigma: 0.10, amp: 1.0, match: 1.0 });
      }
    }
    return { lines, display_items: displayItems };
  }

  function bitStarCancellation(seed) {
    seed = seed === undefined ? 1 : seed;
    const rng = makeRng(seed);
    const xlim = 0.90, ylim = 0.54;
    const nSmall = 54, nLarge = 52, nLetter = 13, nWord = 10;

    function scatter(n, jitter, cols) {
      jitter = jitter === undefined ? 0.035 : jitter;
      cols = cols || Math.max(4, Math.round(Math.sqrt(n * (xlim / ylim))));
      const rows = Math.ceil(n / cols);
      const pts = [];
      let k = 0;
      for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
          if (k >= n) break;
          let gx = -xlim + (2 * xlim * (c + 0.5)) / cols;
          let gy = -ylim + (2 * ylim * (r + 0.5)) / rows;
          gx += rng.uniform(-jitter, jitter) * 2;
          gy += rng.uniform(-jitter, jitter) * 2;
          pts.push([clip(gx, -0.97, 0.97), clip(gy, -0.60, 0.60)]);
          k += 1;
        }
      }
      return pts;
    }

    const items = [], targets = [];
    const smallPts = scatter(nSmall, 0.035, 11);
    const largePts = scatter(nLarge, 0.045, 11);
    for (const [x, y] of smallPts) {
      const d = { x, y, sigma: 0.028, amp: 0.85, match: 1.0, kind: "small_star", target: true };
      items.push(d); targets.push(d);
    }
    for (const [x, y] of largePts) {
      items.push({ x: x + 0.01, y: y + 0.02, sigma: 0.05, amp: 1.25, match: 0.35, kind: "large_star", target: false });
    }
    for (const [x, y] of scatter(nLetter, 0.05, 7)) {
      items.push({ x, y, sigma: 0.035, amp: 0.9, match: 0.25, kind: "letter", target: false });
    }
    for (const [x, y] of scatter(nWord, 0.06, 5)) {
      items.push({ x, y, sigma: 0.07, amp: 1.0, match: 0.15, kind: "word", target: false });
    }
    return { items, targets, target_index: items.map((it, i) => (it.target ? i : -1)).filter((i) => i >= 0) };
  }

  // ------------------------------------------------------------------
  // scoring.py
  // ------------------------------------------------------------------
  function bisectPoints(pctDev) {
    const a = Math.abs(pctDev);
    if (a <= 8) return 3;
    if (a <= 16) return 2;
    if (a <= 30) return 1;
    return 0;
  }

  function scoreBisection(res) {
    const per = res.lines.map((ln) => ({
      y: ln.y, true_center: ln.true_center, b_mark: ln.b_mark,
      pct_dev: ln.pct_dev, bit_points: bisectPoints(ln.pct_dev),
    }));
    const pcts = per.map((p2) => p2.pct_dev);
    const mean = pcts.reduce((s, v) => s + v, 0) / pcts.length;
    let maxAbs = -Infinity, maxSigned = pcts[0];
    for (const v of pcts) if (Math.abs(v) > maxAbs) { maxAbs = Math.abs(v); maxSigned = v; }
    return {
      fixation: res.fixation,
      lines: per,
      mean_pct_dev: mean,
      max_pct_dev: maxSigned,
      bit_line_bisection_score: per.reduce((s, p2) => s + p2.bit_points, 0),
      neglect_sign: mean > 2 ? "right" : mean < -2 ? "left" : "none",
    };
  }

  function scoreStar(res, targets, pageMidline) {
    pageMidline = pageMidline === undefined ? 0.0 : pageMidline;
    const marked = res.marked;
    const nTot = targets.length;
    const tx = targets.map((t) => t.x);
    const cancelled = marked.slice().sort((a, b) => a - b);
    const nCancelled = cancelled.length;
    const leftIds = [], rightIds = [];
    tx.forEach((x, i) => { (x < pageMidline ? leftIds : rightIds).push(i); });
    const nLeftTot = leftIds.length, nRightTot = rightIds.length;
    const cancSet = new Set(cancelled);
    let nLeftC = 0, nRightC = 0;
    for (const i of leftIds) if (cancSet.has(i)) nLeftC += 1;
    for (const i of rightIds) if (cancSet.has(i)) nRightC += 1;

    const xmin = Math.min(...tx), xmax = Math.max(...tx);
    let coc = NaN;
    if (nCancelled) {
      let s = 0.0;
      for (const i of cancelled) s += (2 * (tx[i] - xmin)) / (xmax - xmin) - 1.0;
      coc = s / nCancelled;
    }

    const fx = res.fixations.map((f) => f[0]);
    const fy = res.fixations.map((f) => f[1]);
    const ft = res.fixations.map((f) => f[2]);
    const mid = res.fixations.map((f) => f[3]);
    let pathLen = 0.0;
    for (let i = 1; i < fx.length; i++) pathLen += Math.hypot(fx[i] - fx[i - 1], fy[i] - fy[i - 1]);
    const revisits = mid.filter((m) => m === -2).length;
    const startQuadrant = fx.length === 0 ? "centre" : fx[0] > 0.05 ? "right" : fx[0] < -0.05 ? "left" : "centre";
    const totalTime = ft.length ? ft[ft.length - 1] : 0.0;

    return {
      n_targets: nTot, n_cancelled: nCancelled,
      n_left_cancelled: nLeftC, n_left_total: nLeftTot,
      n_right_cancelled: nRightC, n_right_total: nRightTot,
      left_omissions: nLeftTot - nLeftC, right_omissions: nRightTot - nRightC,
      centre_of_cancellation: coc, revisits, path_length: pathLen,
      start_quadrant: startQuadrant, n_saccades: fx.length, total_time: totalTime,
      bit_star_score: nCancelled,
      neglect_flag: (nLeftTot - nLeftC) - (nRightTot - nRightC) >= 2 || coc > 0.08,
    };
  }

  // ------------------------------------------------------------------
  // run.py: single-run drivers + aggregation across seeds
  // ------------------------------------------------------------------
  function mean(arr) { return arr.reduce((s, v) => s + v, 0) / arr.length; }
  function std(arr) { const m = mean(arr); return Math.sqrt(mean(arr.map((v) => (v - m) * (v - m)))); }

  function _aggregateStarRuns(runs, nSeeds) {
    const keys = ["n_cancelled", "n_left_cancelled", "n_right_cancelled", "left_omissions",
      "right_omissions", "centre_of_cancellation", "revisits", "path_length", "n_saccades",
      "total_time", "bit_star_score"];
    const agg = {};
    for (const k of keys) {
      const vals = runs.map((r) => r[k]).filter((v) => !Number.isNaN(v));
      agg[k] = vals.length ? mean(vals) : NaN;
      if (nSeeds > 1) agg[k + "_sd"] = vals.length ? std(vals) : NaN;
    }
    agg.n_targets = runs[0].n_targets;
    agg.n_left_total = runs[0].n_left_total;
    agg.n_right_total = runs[0].n_right_total;
    agg.neglect_flag = mean(runs.map((r) => (r.neglect_flag ? 1 : 0))) >= 0.5;
    return agg;
  }

  function runStar(p, stim, nSeeds) {
    nSeeds = nSeeds || 1;
    stim = stim || bitStarCancellation(1);
    const { items, targets } = stim;
    const runs = [];
    let lastRes = null, lastModel = null;
    for (let s = 0; s < nSeeds; s++) {
      const m = makeModel(copyWith(p, { seed: p.seed + s }));
      const res = m.runSearch(items, targets);
      runs.push(scoreStar(res, targets));
      lastRes = res; lastModel = m;
    }
    return { agg: _aggregateStarRuns(runs, nSeeds), lastRes, lastModel, stim };
  }

  // same as runStar, but yields to the browser event loop between saccades
  // (via NeglectModel.runSearchAsync) so a progress callback can update the UI.
  async function runStarAsync(p, stim, nSeeds, onProgress) {
    nSeeds = nSeeds || 1;
    stim = stim || bitStarCancellation(1);
    const { items, targets } = stim;
    const runs = [];
    let lastRes = null, lastModel = null;
    for (let s = 0; s < nSeeds; s++) {
      const m = makeModel(copyWith(p, { seed: p.seed + s }));
      const res = await m.runSearchAsync(items, targets, undefined, (prog) => {
        if (onProgress) onProgress({ seed: s, nSeeds, ...prog });
      });
      runs.push(scoreStar(res, targets));
      lastRes = res; lastModel = m;
    }
    return { agg: _aggregateStarRuns(runs, nSeeds), lastRes, lastModel, stim };
  }

  function runBisection(p, stim, nSeeds) {
    nSeeds = nSeeds || 1;
    stim = stim || bitLineBisection();
    const { lines } = stim;
    const runs = [];
    let lastRes = null, lastModel = null;
    for (let s = 0; s < nSeeds; s++) {
      const m = makeModel(copyWith(p, { seed: p.seed + s }));
      const res = m.runBisection(lines);
      runs.push(scoreBisection(res));
      lastRes = res; lastModel = m;
    }
    const mp = runs.map((r) => r.mean_pct_dev);
    const bs = runs.map((r) => r.bit_line_bisection_score);
    const perLine = runs[0].lines.map((_, i) => {
      const pv = runs.map((r) => r.lines[i].pct_dev);
      return { y: runs[0].lines[i].y, pct_dev: mean(pv), pct_dev_sd: nSeeds > 1 ? std(pv) : 0.0 };
    });
    const agg = {
      mean_pct_dev: mean(mp),
      mean_pct_dev_sd: nSeeds > 1 ? std(mp) : 0.0,
      bit_line_bisection_score: mean(bs),
      per_line: perLine,
      fixation: runs[runs.length - 1].fixation,
      neglect_sign: mean(mp) > 2 ? "right" : mean(mp) < -2 ? "left" : "none",
    };
    return { agg, lastRes, lastModel, stim };
  }

  // ------------------------------------------------------------------
  // calibrate.py port: fit the 5-parameter lesion vector to real BIT
  // measurements (random search + coordinate-descent refinement -- the
  // same fallback calibrate.py itself uses when scipy is unavailable).
  // ------------------------------------------------------------------
  const METRIC_SCALE = {
    bisection_pct_dev: 15.0, star_left_omissions: 6.0,
    star_right_omissions: 3.0, star_CoC: 0.15, star_n_cancelled: 8.0,
  };
  const FREE = ["rho_bu_R", "rho_td_R", "rho_tpj_R", "rho_gate_R", "lc"];
  const FIT_LO = [0.15, 0.15, 0.15, 0.15, 0.55];
  const FIT_HI = [1.15, 1.15, 1.15, 1.15, 1.05];

  // one evaluation of the model at a candidate theta (1 bisection run,
  // instant, + `seeds` star-cancellation searches, the expensive part) --
  // async so the browser can repaint progress between saccades.
  async function simulateMetricsAsync(theta, seeds, onSaccade) {
    const p = copyWith(healthy(), theta);
    const bstim = bitLineBisection();
    const sstim = bitStarCancellation(1);
    const bis = [];
    const starList = [];
    for (let s = 0; s < seeds; s++) {
      const m = makeModel(copyWith(p, { seed: s }));
      bis.push(scoreBisection(m.runBisection(bstim.lines)).mean_pct_dev);
      const res = await m.runSearchAsync(sstim.items, sstim.targets, undefined,
        onSaccade ? (prog) => onSaccade({ seed: s, nSeeds: seeds, ...prog }) : undefined);
      starList.push(scoreStar(res, sstim.targets));
    }
    return {
      bisection_pct_dev: mean(bis),
      star_left_omissions: mean(starList.map((x) => x.left_omissions)),
      star_right_omissions: mean(starList.map((x) => x.right_omissions)),
      star_CoC: mean(starList.map((x) => x.centre_of_cancellation)),
      star_n_cancelled: mean(starList.map((x) => x.n_cancelled)),
    };
  }

  // targets: { metric: [value, weight], ... } -- a metric absent from
  // targets is simply not scored (matches calibrate.py's dict semantics).
  async function lossAsync(theta, targets, seeds, onSaccade) {
    const sim = await simulateMetricsAsync(theta, seeds, onSaccade);
    let L = 0.0;
    for (const k of Object.keys(targets)) {
      const [val, w] = targets[k];
      const sc = METRIC_SCALE[k] || 1.0;
      L += w * Math.pow((sim[k] - val) / sc, 2);
    }
    return { L, sim };
  }

  async function fitAsync(targets, seeds, nRandom, seed, opts) {
    opts = opts || {};
    const coordRounds = opts.coordRounds === undefined ? 6 : opts.coordRounds;
    const onProgress = opts.onProgress;
    const onSaccade = opts.onSaccade;
    const rng = makeRng(seed);
    let best = null;
    let evalCount = 0;
    const totalEstimate = nRandom + coordRounds * FREE.length * 2;
    const saccadeCb = onSaccade ? (prog) => onSaccade({ evalCount: evalCount + 1, totalEstimate, ...prog }) : undefined;

    for (let i = 0; i < nRandom; i++) {
      const theta = {};
      FREE.forEach((k, idx) => { theta[k] = FIT_LO[idx] + (FIT_HI[idx] - FIT_LO[idx]) * rng.uniform(); });
      const { L, sim } = await lossAsync(theta, targets, seeds, saccadeCb);
      evalCount += 1;
      if (!best || L < best.L) best = { L, theta, sim };
      if (onProgress) onProgress({ phase: "random", evalCount, totalEstimate, L, bestL: best.L });
    }

    let step = 0.08;
    for (let round = 0; round < coordRounds; round++) {
      let improved = false;
      for (let i = 0; i < FREE.length; i++) {
        const k = FREE[i];
        for (const d of [step, -step]) {
          const cand = Object.assign({}, best.theta);
          cand[k] = Math.min(FIT_HI[i], Math.max(FIT_LO[i], cand[k] + d));
          const { L, sim } = await lossAsync(cand, targets, seeds, saccadeCb);
          evalCount += 1;
          if (L < best.L) { best = { L, theta: cand, sim }; improved = true; }
          if (onProgress) onProgress({ phase: "coord", evalCount, totalEstimate, L, bestL: best.L });
        }
      }
      step *= 0.6;
      if (!improved) break;
    }

    return { loss: best.L, theta: best.theta, simulated: best.sim };
  }

  // ------------------------------------------------------------------
  global.HemiNeglect = {
    makeRng, sigmoid, linspace,
    newParams, copyWith, gainArousal,
    healthy, lesion, lesionPerceptual, lesionPremotor, lesionDisengage,
    PRESETS, PRESET_ORDER,
    makeModel,
    bitLineBisection, bitStarCancellation,
    scoreBisection, scoreStar,
    runStar, runStarAsync, runBisection,
    METRIC_SCALE, FREE, FIT_LO, FIT_HI,
    simulateMetricsAsync, lossAsync, fitAsync,
  };
})(typeof window !== "undefined" ? window : globalThis);
