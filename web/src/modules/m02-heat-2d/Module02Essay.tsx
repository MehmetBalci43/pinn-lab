import { useEffect, useMemo, useRef, useState } from "react";
import { RotateCcw } from "lucide-react";
import { MathBlock } from "../../core/components/MathBlock";
import { colormapGradientCSS, getColormapLUT } from "../../core/utils/colormaps";
import { CodeToggle } from "../../essay/CodeToggle";

export interface Module02Bundle {
  module_id: string;
  title: string;
  wall_sec: number;
  alpha_true: number;
  alpha_init: number;
  alpha_pred: number;
  alpha_error_pct: number;
  field_l2_error_pct: number;
  noise_pct: number;
  num_sensors_spatial: number;
  sensor_xy: [number, number][];
  grid: { nt: number; ny: number; nx: number; t_values: number[] };
  binary: {
    filename: string;
    exact_slice: { offset_floats: number; length_floats: number; shape: number[]; min: number; max: number };
    pred_slice: { offset_floats: number; length_floats: number; shape: number[]; min: number; max: number };
  };
  history: { steps: number[]; phase: string[]; loss: number[]; alpha: number[] };
}

export interface LoadedModule02 {
  bundle: Module02Bundle;
  exact3D: Float32Array;
  pred3D: Float32Array;
}

const LAPLACIAN_2D_CODE = `# 2D Isı Difüzyonu: (x, y, t) -> T̂(x, y, t) için 2D Laplasyen AutoDiff
T_col   = net(torch.cat([x_c, y_c, t_c], dim=1))
dT_dt   = torch.autograd.grad(T_col, t_c, grad_outputs=ones, create_graph=True)[0]
dT_dx   = torch.autograd.grad(T_col, x_c, grad_outputs=ones, create_graph=True)[0]
d2T_dx2 = torch.autograd.grad(dT_dx, x_c, grad_outputs=ones, create_graph=True)[0]
dT_dy   = torch.autograd.grad(T_col, y_c, grad_outputs=ones, create_graph=True)[0]
d2T_dy2 = torch.autograd.grad(dT_dy, y_c, grad_outputs=ones, create_graph=True)[0]

# 2D PDE Kalıntısı: dT/dt - alpha * (d²T/dx² + d²T/dy²) = 0
loss_pde = torch.mean((dT_dt - p_alpha * (d2T_dx2 + d2T_dy2)) ** 2)`;

/**
 * Chapter 2.1: Interactive 60 FPS 2D Thermal Plate (Click/drag to inject heat!)
 */
export function M02Chapter1LivePlate({ isActive }: { isActive: boolean }) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const isActiveRef = useRef(isActive);
  isActiveRef.current = isActive;

  const [alpha, setAlpha] = useState(0.05);
  const alphaRef = useRef(alpha);
  alphaRef.current = alpha;

  const N = 64;
  const gridRef = useRef<Float32Array>(new Float32Array(N * N));
  const nextRef = useRef<Float32Array>(new Float32Array(N * N));
  const pointerDownRef = useRef(false);

  const seedInitialModes = () => {
    const u = gridRef.current;
    for (let j = 0; j < N; j++) {
      const y = j / (N - 1);
      for (let i = 0; i < N; i++) {
        const x = i / (N - 1);
        const val =
          Math.sin(Math.PI * x) * Math.sin(Math.PI * y) +
          0.5 * Math.sin(2 * Math.PI * x) * Math.sin(Math.PI * y);
        u[j * N + i] = Math.max(0, val);
      }
    }
  };

  useEffect(() => {
    seedInitialModes();
  }, []);

  const injectHeat = (clientX: number, clientY: number) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const gx = Math.floor(((clientX - rect.left) / rect.width) * (N - 1));
    const gy = Math.floor(((clientY - rect.top) / rect.height) * (N - 1));
    const u = gridRef.current;
    for (let dj = -3; dj <= 3; dj++) {
      for (let di = -3; di <= 3; di++) {
        const ii = gx + di;
        const jj = gy + dj;
        if (ii > 0 && ii < N - 1 && jj > 0 && jj < N - 1) {
          const r2 = di * di + dj * dj;
          if (r2 <= 9) {
            u[jj * N + ii] = Math.min(1.4, u[jj * N + ii] + 0.45 * Math.exp(-r2 / 4));
          }
        }
      }
    }
  };

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const lut = getColormapLUT("inferno");
    const off = document.createElement("canvas");
    off.width = N;
    off.height = N;
    const octx = off.getContext("2d")!;
    const img = octx.createImageData(N, N);

    let animId = 0;
    const stepFrame = () => {
      if (!isActiveRef.current) {
        animId = requestAnimationFrame(stepFrame);
        return;
      }

      // Explicit 2D FTCS diffusion substeps (guaranteed stable r <= 0.2)
      const r = Math.min(0.22, alphaRef.current * 2.2);
      for (let s = 0; s < 3; s++) {
        const u = gridRef.current;
        const un = nextRef.current;
        un.fill(0);
        for (let j = 1; j < N - 1; j++) {
          const row = j * N;
          for (let i = 1; i < N - 1; i++) {
            const idx = row + i;
            un[idx] =
              u[idx] +
              r * (u[idx - 1] + u[idx + 1] + u[idx - N] + u[idx + N] - 4 * u[idx]);
          }
        }
        gridRef.current = un;
        nextRef.current = u;
      }

      const u = gridRef.current;
      for (let k = 0; k < N * N; k++) {
        const norm = Math.min(1, Math.max(0, u[k] / 1.25));
        const li = Math.round(norm * 255) * 3;
        img.data[k * 4] = lut[li];
        img.data[k * 4 + 1] = lut[li + 1];
        img.data[k * 4 + 2] = lut[li + 2];
        img.data[k * 4 + 3] = 255;
      }
      octx.putImageData(img, 0, 0);

      const w = canvas.clientWidth;
      const h = canvas.clientHeight;
      if (w > 0 && h > 0) {
        const dpr = Math.min(window.devicePixelRatio || 1, 2);
        if (canvas.width !== Math.floor(w * dpr) || canvas.height !== Math.floor(h * dpr)) {
          canvas.width = Math.floor(w * dpr);
          canvas.height = Math.floor(h * dpr);
          ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        }
        ctx.imageSmoothingEnabled = true;
        ctx.drawImage(off, 0, 0, w, h);
      }

      animId = requestAnimationFrame(stepFrame);
    };

    animId = requestAnimationFrame(stepFrame);
    return () => cancelAnimationFrame(animId);
  }, []);

  return (
    <div className="flex flex-col">
      <div className="mb-6 max-w-2xl">
        <div className="font-mono text-xs tracking-[0.16em] text-[#FF6B2C] uppercase">
          Modül 02 · Bölüm 01
        </div>
        <h1 className="mt-2 text-2xl font-semibold tracking-tight text-zinc-100 sm:text-3xl">
          2D Isı Difüzyonu: Plaka Üzerinde Yayılım
        </h1>
        <p className="mt-2.5 text-base leading-relaxed text-zinc-400">
          2 boyuta geçtiğimizde ısı hem <MathBlock latex="x" /> hem <MathBlock latex="y" />{" "}
          ekseninde yayılır. Plakanın herhangi bir yerine <strong>tıkla veya sürükle</strong>{" "}
          ve ısının 2D Laplasyen ile nasıl dağıldığını izle:
        </p>
        <div className="mt-3 text-base text-zinc-200">
          <MathBlock
            latex={String.raw`\frac{\partial T}{\partial t} = \alpha\left(\frac{\partial^2 T}{\partial x^2} + \frac{\partial^2 T}{\partial y^2}\right)`}
          />
        </div>
      </div>

      <div className="flex flex-col items-center gap-5 sm:flex-row sm:items-stretch">
        <canvas
          ref={canvasRef}
          onPointerDown={(e) => {
            pointerDownRef.current = true;
            injectHeat(e.clientX, e.clientY);
          }}
          onPointerMove={(e) => {
            if (pointerDownRef.current) injectHeat(e.clientX, e.clientY);
          }}
          onPointerUp={() => (pointerDownRef.current = false)}
          onPointerLeave={() => (pointerDownRef.current = false)}
          className="h-[290px] w-[290px] shrink-0 cursor-crosshair rounded-lg border border-white/15 sm:h-[310px] sm:w-[310px]"
        />

        <div className="flex flex-1 flex-col justify-between py-2">
          <div className="space-y-5">
            <div>
              <div className="flex items-baseline justify-between text-sm">
                <span className="text-zinc-300">
                  2D Difüzivite (<MathBlock latex="\alpha" />)
                </span>
                <span className="font-mono text-xs tabular-nums text-[#FF6B2C]">
                  {alpha.toFixed(3)}
                </span>
              </div>
              <input
                type="range"
                className="essay-slider mt-3"
                min={0.01}
                max={0.1}
                step={0.005}
                value={alpha}
                onChange={(e) => setAlpha(parseFloat(e.target.value))}
              />
            </div>

            <button
              onClick={seedInitialModes}
              className="inline-flex items-center gap-2 rounded-full border border-white/15 px-3.5 py-1.5 font-mono text-xs text-zinc-300 transition hover:bg-white/5 hover:text-zinc-100"
            >
              <RotateCcw className="h-3.5 w-3.5" />
              Başlangıç Modlarını Yenile
            </button>
          </div>

          <div className="mt-6">
            <div className="mb-1.5 font-mono text-[10.5px] text-zinc-500">
              Sıcaklık Skalası (Inferno) · Kenarlar T = 0
            </div>
            <div
              className="h-2.5 w-full rounded-full border border-white/15"
              style={{ background: colormapGradientCSS("inferno") }}
            />
          </div>
        </div>
      </div>
    </div>
  );
}

/**
 * Chapter 2.2: 2D Inverse PINN Reconstruction (Exact vs. PINN + 36 noisy sensors)
 */
export function M02Chapter2Reconstruct({
  data,
  isActive,
}: {
  data: LoadedModule02;
  isActive: boolean;
}) {
  const { bundle, exact3D, pred3D } = data;
  const { nt, ny, nx, t_values } = bundle.grid;
  const [tIdx, setTIdx] = useState(4);

  const exactRef = useRef<HTMLCanvasElement | null>(null);
  const predRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    if (!isActive) return;
    const lut = getColormapLUT("inferno");

    const renderSlice = (
      canvas: HTMLCanvasElement | null,
      arr: Float32Array,
      showSensors: boolean
    ) => {
      if (!canvas) return;
      const ctx = canvas.getContext("2d");
      if (!ctx) return;

      const off = document.createElement("canvas");
      off.width = nx;
      off.height = ny;
      const octx = off.getContext("2d")!;
      const img = octx.createImageData(nx, ny);
      const offset = tIdx * ny * nx;

      for (let j = 0; j < ny; j++) {
        for (let i = 0; i < nx; i++) {
          const val = arr[offset + j * nx + i];
          const norm = Math.min(1, Math.max(0, val / 1.25));
          const li = Math.round(norm * 255) * 3;
          const pi = ((ny - 1 - j) * nx + i) * 4;
          img.data[pi] = lut[li];
          img.data[pi + 1] = lut[li + 1];
          img.data[pi + 2] = lut[li + 2];
          img.data[pi + 3] = 255;
        }
      }
      octx.putImageData(img, 0, 0);

      const w = canvas.clientWidth;
      const h = canvas.clientHeight;
      if (w <= 0 || h <= 0) return;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      canvas.width = Math.floor(w * dpr);
      canvas.height = Math.floor(h * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.imageSmoothingEnabled = true;
      ctx.drawImage(off, 0, 0, w, h);

      if (showSensors) {
        ctx.fillStyle = "rgba(34, 211, 238, 0.85)";
        for (const [sx, sy] of bundle.sensor_xy) {
          ctx.beginPath();
          ctx.arc(sx * w, (1 - sy) * h, 2.5, 0, Math.PI * 2);
          ctx.fill();
        }
      }
    };

    renderSlice(exactRef.current, exact3D, true);
    renderSlice(predRef.current, pred3D, false);
  }, [isActive, tIdx, exact3D, pred3D, nx, ny, bundle.sensor_xy]);

  return (
    <div className="flex flex-col">
      <div className="mb-6 max-w-2xl">
        <div className="font-mono text-xs tracking-[0.16em] text-[#FF6B2C] uppercase">
          Modül 02 · Bölüm 02
        </div>
        <h1 className="mt-2 text-2xl font-semibold tracking-tight text-zinc-100 sm:text-3xl">
          36 Gürültülü Sensörden 2D Alan Rekonstrüksiyonu
        </h1>
        <p className="mt-2.5 text-base leading-relaxed text-zinc-400">
          Sadece 6×6 = 36 adet %5 gürültülü sensör noktasından (mavi noktalar) 2D PINN
          tüm plakayı <strong className="text-[#34D399]">%{bundle.field_l2_error_pct}</strong>{" "}
          alan hatasıyla yeniden inşa eder.
        </p>
      </div>

      <div className="grid grid-cols-1 gap-6 sm:grid-cols-2">
        <div>
          <div className="mb-2 flex justify-between font-mono text-xs text-zinc-400">
            <span className="text-[#22D3EE]">Gerçek 2D Alan + 36 Sensör</span>
            <span>t = {t_values[tIdx].toFixed(2)}</span>
          </div>
          <canvas
            ref={exactRef}
            className="h-[250px] w-full rounded-lg border border-white/10"
          />
        </div>
        <div>
          <div className="mb-2 flex justify-between font-mono text-xs text-zinc-400">
            <span className="text-[#FF6B2C]">2D PINN Tahmini</span>
            <span className="text-[#34D399]">L₂: %{bundle.field_l2_error_pct}</span>
          </div>
          <canvas
            ref={predRef}
            className="h-[250px] w-full rounded-lg border border-white/10"
          />
        </div>
      </div>

      <div className="mt-5 flex items-center gap-4">
        <span className="font-mono text-xs text-zinc-500">Zaman t:</span>
        <input
          type="range"
          className="essay-slider flex-1"
          min={0}
          max={nt - 1}
          value={tIdx}
          onChange={(e) => setTIdx(Number(e.target.value))}
        />
        <span className="w-16 text-right font-mono text-xs tabular-nums text-zinc-300">
          {t_values[tIdx].toFixed(2)} s
        </span>
      </div>
    </div>
  );
}

/**
 * Chapter 2.3: 2D Inverse α Discovery & 2D Laplacian PyTorch Code
 */
export function M02Chapter3Discovery({ data }: { data: LoadedModule02 }) {
  const { bundle } = data;
  const { steps, alpha, phase } = bundle.history;
  const maxStep = Math.max(1, steps[steps.length - 1] ?? 1);
  const lbfgsIdx = phase.findIndex((p) => p === "lbfgs");
  const lbfgsStep = lbfgsIdx >= 0 ? steps[lbfgsIdx] : null;

  const { yMin, yMax } = useMemo(() => {
    const all = [...alpha, bundle.alpha_true];
    const lo = Math.min(...all);
    const hi = Math.max(...all);
    const pad = Math.max((hi - lo) * 0.18, 0.005);
    return { yMin: lo - pad, yMax: hi + pad };
  }, [alpha, bundle.alpha_true]);

  const W = 760;
  const H = 225;
  const pad = { top: 18, right: 20, bottom: 30, left: 56 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;
  const toX = (s: number) => pad.left + (s / maxStep) * plotW;
  const toY = (v: number) => pad.top + plotH * (1 - (v - yMin) / Math.max(1e-6, yMax - yMin));
  const pathD = alpha
    .map((v, i) => `${i === 0 ? "M" : "L"}${toX(steps[i]).toFixed(1)},${toY(v).toFixed(1)}`)
    .join(" ");

  return (
    <div className="flex flex-col">
      <div className="mb-6 max-w-2xl">
        <div className="font-mono text-xs tracking-[0.16em] text-[#FF6B2C] uppercase">
          Modül 02 · Bölüm 03
        </div>
        <h1 className="mt-2 text-2xl font-semibold tracking-tight text-zinc-100 sm:text-3xl">
          2D Ters Problem: Bilinmeyen α Keşfi
        </h1>
        <p className="mt-2.5 text-base leading-relaxed text-zinc-400">
          Başlangıç tahmini <span className="font-mono text-zinc-200">{bundle.alpha_init}</span>{" "}
          olan difüzivite, 2D Laplasyen cezası + L-BFGS ile{" "}
          <strong className="text-[#34D399]">{bundle.wall_sec} saniyede</strong> gerçek değere (
          <span className="font-mono text-[#22D3EE]">{bundle.alpha_true}</span>) sadece{" "}
          <strong className="text-[#34D399]">%{bundle.alpha_error_pct}</strong> hatayla kilitlendi.
        </p>
      </div>

      <svg viewBox={`0 0 ${W} ${H}`} className="w-full overflow-visible">
        <line
          x1={pad.left}
          x2={W - pad.right}
          y1={toY(bundle.alpha_true)}
          y2={toY(bundle.alpha_true)}
          stroke="#22D3EE"
          strokeWidth="1.6"
          strokeDasharray="6 4"
        />
        <text
          x={pad.left - 8}
          y={toY(bundle.alpha_true) + 3.5}
          textAnchor="end"
          fill="#22D3EE"
          fontSize="10.5"
          fontFamily="JetBrains Mono, monospace"
        >
          {bundle.alpha_true.toFixed(3)}
        </text>

        {lbfgsStep !== null && (
          <g>
            <line
              x1={toX(lbfgsStep)}
              x2={toX(lbfgsStep)}
              y1={pad.top}
              y2={pad.top + plotH}
              stroke="#34D399"
              strokeWidth="1.5"
              strokeDasharray="4 4"
            />
            <text
              x={toX(lbfgsStep) + 8}
              y={pad.top + 14}
              fill="#34D399"
              fontSize="11"
              fontFamily="JetBrains Mono, monospace"
            >
              Adam → L-BFGS
            </text>
          </g>
        )}

        <line
          x1={pad.left}
          x2={W - pad.right}
          y1={pad.top + plotH}
          y2={pad.top + plotH}
          stroke="rgba(255,255,255,0.12)"
        />
        <path d={pathD} fill="none" stroke="#FF6B2C" strokeWidth="2.8" strokeLinecap="round" />

        <text x={pad.left} y={H - 6} fill="#71717a" fontSize="10.5" fontFamily="JetBrains Mono, monospace">
          0
        </text>
        <text x={W - pad.right} y={H - 6} textAnchor="end" fill="#71717a" fontSize="10.5" fontFamily="JetBrains Mono, monospace">
          {maxStep.toLocaleString()} adım · Sonuç: {bundle.alpha_pred.toFixed(5)}
        </text>
      </svg>

      <CodeToggle
        title="2D Laplasyen AutoDiff PyTorch Kodunu Gör"
        filename="engine/pinn_lab/modules/m02_heat_2d/model.py"
        code={LAPLACIAN_2D_CODE}
      />
    </div>
  );
}
