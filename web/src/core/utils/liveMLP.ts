/**
 * Real-time in-browser PyTorch MLP forward pass + EXACT analytical 1st & 2nd derivatives.
 *
 * Uses forward-mode Jet propagation (value, d/dx, d2/dx2, d/dt) through tanh layers:
 *   y   = tanh(z)
 *   y'  = (1 - y^2) * z'
 *   y'' = (1 - y^2) * z'' - 2 * y * (1 - y^2) * (z')^2
 *
 * Zero dependencies, executes in <0.05 ms for any continuous (x, t) coordinate!
 */

export interface LinearLayerWeights {
  W: number[][]; // [out_dim][in_dim]
  b: number[];   // [out_dim]
}

export interface LiveMLPCheckpoint {
  step: number;
  alpha: number;
  q_w: number;
  layers: LinearLayerWeights[];
}

export interface LiveMLPBundle {
  architecture: number[];
  activation: string;
  scaling: {
    L: number;
    t_max: number;
    T_ref: number;
    k: number;
  };
  early: LiveMLPCheckpoint;
  converged: LiveMLPCheckpoint;
}

export interface LiveEvalResult {
  T: number;        // °C
  dT_dt: number;    // °C/s
  dT_dx: number;    // °C/m
  d2T_dx2: number;  // °C/m^2
  lhs: number;      // dT/dt
  rhs: number;      // alpha * d2T/dx2
  residual: number; // |dT/dt - alpha * d2T/dx2|
}

/**
 * Evaluate exact T(x, t) and its analytical partial derivatives using trained PyTorch weights.
 */
export function evaluateLiveMLP(
  bundle: LiveMLPBundle,
  ckpt: LiveMLPCheckpoint,
  xPhys: number,
  tPhys: number
): LiveEvalResult {
  const { L, t_max, T_ref } = bundle.scaling;
  const xHat = xPhys / L;
  const tHat = tPhys / t_max;

  // Forward-mode jet state for each neuron:
  // val: f, dx: df/dx_hat, dxx: d2f/dx_hat^2, dt: df/dt_hat
  let val = [xHat, tHat];
  let dx = [1, 0];
  let dxx = [0, 0];
  let dt = [0, 1];

  const layers = ckpt.layers;
  for (let li = 0; li < layers.length; li++) {
    const { W, b } = layers[li];
    const outDim = W.length;
    const inDim = val.length;
    const isLast = li === layers.length - 1;

    const nextVal = new Array<number>(outDim);
    const nextDx = new Array<number>(outDim);
    const nextDxx = new Array<number>(outDim);
    const nextDt = new Array<number>(outDim);

    for (let o = 0; o < outDim; o++) {
      const row = W[o];
      let z = b[o];
      let zx = 0;
      let zxx = 0;
      let zt = 0;
      for (let i = 0; i < inDim; i++) {
        const w = row[i];
        z += w * val[i];
        zx += w * dx[i];
        zxx += w * dxx[i];
        zt += w * dt[i];
      }

      if (isLast) {
        nextVal[o] = z;
        nextDx[o] = zx;
        nextDxx[o] = zxx;
        nextDt[o] = zt;
      } else {
        const y = Math.tanh(z);
        const sech2 = 1.0 - y * y;
        nextVal[o] = y;
        nextDx[o] = sech2 * zx;
        nextDxx[o] = sech2 * (zxx - 2.0 * y * zx * zx);
        nextDt[o] = sech2 * zt;
      }
    }

    val = nextVal;
    dx = nextDx;
    dxx = nextDxx;
    dt = nextDt;
  }

  // Convert back from dimensionless derivatives to physical units
  const T = val[0] * T_ref;
  const dT_dx = dx[0] * (T_ref / L);
  const d2T_dx2 = dxx[0] * (T_ref / (L * L));
  const dT_dt = dt[0] * (T_ref / t_max);

  const lhs = dT_dt;
  const rhs = ckpt.alpha * d2T_dx2;
  const residual = Math.abs(lhs - rhs);

  return { T, dT_dt, dT_dx, d2T_dx2, lhs, rhs, residual };
}
