/**
 * Real-time 1D Unsteady Heat Conduction Solver (Dual Neumann BCs).
 *
 * Designed behind a clean `ForwardSolver1D` interface so heavier 2D/3D modules
 * can swap in a Rust/WASM backend without modifying UI components.
 *
 * Uses second-order Crank-Nicolson implicit scheme with Thomas tridiagonal solver
 * (unconditionally stable, <0.05 ms per step in pure TypeScript).
 */

export type FluxMode = "constant" | "linear" | "sinusoidal";

export interface HeatSimParams {
  L: number;           // Wall thickness [m]
  alpha: number;       // Thermal diffusivity [m^2/s]
  k: number;           // Thermal conductivity [W/(m*K)]
  q0: number;          // Base heat flux [W/m^2]
  q1: number;          // Time-varying amplitude/slope
  fluxMode: FluxMode;
  omega: number;       // Angular frequency [rad/s] for sinusoidal mode
}

export interface MaterialPreset {
  id: string;
  name: string;
  alpha: number;       // m^2/s
  k: number;           // W/(m*K)
  note: string;
}

export const MATERIAL_PRESETS: MaterialPreset[] = [
  {
    id: "aluminum",
    name: "Aluminum (Paper)",
    alpha: 9.868e-5,
    k: 237.0,
    note: "Billah et al. (2023) baseline",
  },
  {
    id: "copper",
    name: "Copper",
    alpha: 1.11e-4,
    k: 401.0,
    note: "High conductivity, shallow gradient",
  },
  {
    id: "steel",
    name: "Carbon Steel",
    alpha: 1.4e-5,
    k: 50.0,
    note: "Steep front, slow thermal diffusion",
  },
  {
    id: "titanium",
    name: "Titanium Alloy",
    alpha: 8.8e-6,
    k: 21.9,
    note: "Intense left-wall heat accumulation",
  },
];

export function evaluateFlux(params: HeatSimParams, t: number): number {
  switch (params.fluxMode) {
    case "constant":
      return params.q0;
    case "linear":
      return params.q0 + params.q1 * t;
    case "sinusoidal":
      return Math.max(0, params.q0 + params.q1 * Math.sin(params.omega * t));
  }
}

export class CrankNicolsonHeat1D {
  readonly nx: number;
  readonly x: Float64Array;
  u: Float64Array;
  t: number = 0;

  // Scratch buffers for zero-allocation 60fps stepping
  private readonly rhs: Float64Array;
  private readonly cPrime: Float64Array;
  private readonly dPrime: Float64Array;

  constructor(nx = 121, L = 1.0) {
    this.nx = nx;
    this.x = new Float64Array(nx);
    for (let i = 0; i < nx; i++) {
      this.x[i] = (i / (nx - 1)) * L;
    }
    this.u = new Float64Array(nx);
    this.rhs = new Float64Array(nx);
    this.cPrime = new Float64Array(nx);
    this.dPrime = new Float64Array(nx);
  }

  reset(): void {
    this.u.fill(0);
    this.t = 0;
  }

  /** Advance simulation by `dt` seconds using Crank-Nicolson + Thomas algorithm. */
  step(dt: number, params: HeatSimParams): void {
    const n = this.nx;
    const dx = params.L / (n - 1);
    const r = (params.alpha * dt) / (2.0 * dx * dx);

    const qCurr = evaluateFlux(params, this.t);
    const qNext = evaluateFlux(params, this.t + dt);

    const u = this.u;
    const rhs = this.rhs;

    // Build RHS with ghost-node Neumann BCs
    rhs[0] =
      (1.0 - 2.0 * r) * u[0] +
      2.0 * r * u[1] +
      2.0 * r * (dx / params.k) * (qCurr + qNext);

    for (let i = 1; i < n - 1; i++) {
      rhs[i] = r * u[i - 1] + (1.0 - 2.0 * r) * u[i] + r * u[i + 1];
    }

    rhs[n - 1] = 2.0 * r * u[n - 2] + (1.0 - 2.0 * r) * u[n - 1];

    // Thomas algorithm for tridiagonal system:
    // main diag b_i = 1 + 2r
    // upper diag c_0 = -2r, c_i = -r
    // lower diag a_{n-1} = -2r, a_i = -r
    const b = 1.0 + 2.0 * r;
    const cp = this.cPrime;
    const dp = this.dPrime;

    cp[0] = (-2.0 * r) / b;
    dp[0] = rhs[0] / b;

    for (let i = 1; i < n; i++) {
      const a = i === n - 1 ? -2.0 * r : -r;
      const c = i === n - 1 ? 0.0 : -r;
      const denom = b - a * cp[i - 1];
      cp[i] = c / denom;
      dp[i] = (rhs[i] - a * dp[i - 1]) / denom;
    }

    u[n - 1] = dp[n - 1];
    for (let i = n - 2; i >= 0; i--) {
      u[i] = dp[i] - cp[i] * u[i + 1];
    }

    this.t += dt;
  }

  /** Linearly interpolate temperature at any physical coordinate xPos in [0, L]. */
  sampleAt(xPos: number, L: number): number {
    const idxFloat = Math.min(1, Math.max(0, xPos / L)) * (this.nx - 1);
    const i0 = Math.floor(idxFloat);
    const i1 = Math.min(this.nx - 1, i0 + 1);
    const frac = idxFloat - i0;
    return this.u[i0] * (1 - frac) + this.u[i1] * frac;
  }
}
