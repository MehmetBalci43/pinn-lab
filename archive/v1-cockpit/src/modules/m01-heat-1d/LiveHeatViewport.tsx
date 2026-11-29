import { useEffect, useRef, useState } from "react";
import { Pause, Play, RotateCcw, SlidersHorizontal, X } from "lucide-react";
import { MathBlock } from "../../core/components/MathBlock";
import {
  colormapGradientCSS,
  getColormapLUT,
} from "../../core/utils/colormaps";
import {
  CrankNicolsonHeat1D,
  evaluateFlux,
  FluxMode,
  HeatSimParams,
  MATERIAL_PRESETS,
} from "./heatSolver";

const SENSOR_XS = [0.3, 0.6, 0.9]; // Billah et al. (2023) Fig. 3 spatial probes
const MAX_SIM_TIME = 3600;

interface LiveHeatViewportProps {
  isActive: boolean;
}

export function LiveHeatViewport({ isActive }: LiveHeatViewportProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const solverRef = useRef<CrankNicolsonHeat1D>(new CrankNicolsonHeat1D(121, 1.0));
  const isActiveRef = useRef(isActive);
  isActiveRef.current = isActive;

  const [materialId, setMaterialId] = useState("aluminum");
  const [alpha, setAlpha] = useState(9.868e-5);
  const [kCond, setKCond] = useState(237.0);
  const [q0, setQ0] = useState(10000);
  const [fluxMode, setFluxMode] = useState<FluxMode>("constant");
  const [playing, setPlaying] = useState(true);
  const [speed, setSpeed] = useState(120); // sim seconds per real second
  const [drawerOpen, setDrawerOpen] = useState(true);

  const [telemetry, setTelemetry] = useState({
    t: 0,
    tLeft: 0,
    tRight: 0,
    qNow: 10000,
    probes: [0, 0, 0],
    fo: 0,
  });

  const paramsRef = useRef<HeatSimParams>({
    L: 1.0,
    alpha,
    k: kCond,
    q0,
    q1: 5.0,
    fluxMode,
    omega: (2 * Math.PI) / 1600,
  });

  useEffect(() => {
    paramsRef.current = {
      L: 1.0,
      alpha,
      k: kCond,
      q0,
      q1: fluxMode === "linear" ? 5.0 : Math.min(q0 * 0.65, 10000),
      fluxMode,
      omega: (2 * Math.PI) / 1600,
    };
  }, [alpha, kCond, q0, fluxMode]);

  const playingRef = useRef(playing);
  playingRef.current = playing;
  const speedRef = useRef(speed);
  speedRef.current = speed;

  const handleReset = () => {
    solverRef.current.reset();
    setTelemetry({
      t: 0,
      tLeft: 0,
      tRight: 0,
      qNow: evaluateFlux(paramsRef.current, 0),
      probes: [0, 0, 0],
      fo: 0,
    });
  };

  const applyMaterial = (id: string) => {
    const preset = MATERIAL_PRESETS.find((m) => m.id === id);
    if (!preset) return;
    setMaterialId(id);
    setAlpha(preset.alpha);
    setKCond(preset.k);
  };

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const lut = getColormapLUT("inferno");
    let animId = 0;
    let lastTs = performance.now();
    let lastHudUpdate = 0;
    let particlePhase = 0;

    // Resize observer for crisp HiDPI rendering
    const resize = () => {
      const rect = canvas.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      canvas.width = Math.max(1, Math.floor(rect.width * dpr));
      canvas.height = Math.max(1, Math.floor(rect.height * dpr));
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    };
    resize();
    const ro = new ResizeObserver(resize);
    ro.observe(canvas);

    const frame = (now: number) => {
      const dtReal = Math.min(0.05, (now - lastTs) / 1000);
      lastTs = now;

      // Preserve exact state & pause stepping when tab is hidden
      if (!isActiveRef.current) {
        animId = requestAnimationFrame(frame);
        return;
      }

      const solver = solverRef.current;
      const p = paramsRef.current;

      if (playingRef.current) {
        const simDelta = dtReal * speedRef.current;
        const substeps = 4;
        const subDt = simDelta / substeps;
        for (let s = 0; s < substeps; s++) {
          if (solver.t + subDt > MAX_SIM_TIME) {
            solver.reset();
          }
          solver.step(subDt, p);
        }
        particlePhase += dtReal * (1.2 + (evaluateFlux(p, solver.t) / 15000) * 1.8);
      }

      const w = canvas.clientWidth;
      const h = canvas.clientHeight;
      if (w <= 0 || h <= 0) {
        animId = requestAnimationFrame(frame);
        return;
      }
      // Ensure HiDPI backing store matches current visible dimensions after tab return
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const targetW = Math.floor(w * dpr);
      const targetH = Math.floor(h * dpr);
      if (canvas.width !== targetW || canvas.height !== targetH) {
        canvas.width = targetW;
        canvas.height = targetH;
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      }

      // Update React HUD at ~15Hz (Canvas stays 60fps with zero React re-render)
      if (now - lastHudUpdate > 66) {
        lastHudUpdate = now;
        setTelemetry({
          t: solver.t,
          tLeft: solver.u[0],
          tRight: solver.u[solver.nx - 1],
          qNow: evaluateFlux(p, solver.t),
          probes: SENSOR_XS.map((x) => solver.sampleAt(x, p.L)),
          fo: (p.alpha * solver.t) / (p.L * p.L),
        });
      }

      // Clear obsidian ground
      ctx.fillStyle = "#050507";
      ctx.fillRect(0, 0, w, h);

      // Subtle technical grid
      ctx.strokeStyle = "rgba(255, 255, 255, 0.03)";
      ctx.lineWidth = 1;
      const gridStep = 48;
      ctx.beginPath();
      for (let gx = gridStep; gx < w; gx += gridStep) {
        ctx.moveTo(gx, 0);
        ctx.lineTo(gx, h);
      }
      for (let gy = gridStep; gy < h; gy += gridStep) {
        ctx.moveTo(0, gy);
        ctx.lineTo(w, gy);
      }
      ctx.stroke();

      // Layout regions inside full-bleed viewport
      const rightReserve = drawerOpen && w > 900 ? 316 : 36;
      const leftPad = Math.max(72, Math.min(140, w * 0.11));
      const availW = Math.max(260, w - leftPad - rightReserve - 40);

      const profileTop = Math.max(92, h * 0.15);
      const profileH = Math.max(115, h * 0.25);
      const wallTop = profileTop + profileH + 42;
      const wallH = Math.max(130, Math.min(230, h * 0.3));

      const wallX = leftPad;
      const wallW = availW;

      // Dynamic temperature display ceiling (minimum 30°C so aluminum case fills nicely)
      const peakT = Math.max(30, solver.u[0] * 1.15);

      // 1. Left-wall radiant heat glow
      const qNow = evaluateFlux(p, solver.t);
      const fluxRatio = Math.min(1.3, Math.max(0, qNow / 20000));
      const glow = ctx.createRadialGradient(
        wallX,
        wallTop + wallH / 2,
        10,
        wallX,
        wallTop + wallH / 2,
        wallH * 0.95
      );
      glow.addColorStop(0, `rgba(255, 107, 44, ${0.22 * fluxRatio})`);
      glow.addColorStop(0.5, `rgba(225, 29, 72, ${0.09 * fluxRatio})`);
      glow.addColorStop(1, "rgba(5, 5, 7, 0)");
      ctx.fillStyle = glow;
      ctx.fillRect(wallX - wallH, wallTop - 60, wallH * 1.6, wallH + 120);

      // 2. Animated Heat Flux Arrows & Particles at x = 0
      const numArrows = 6;
      const arrowSpan = Math.min(72, leftPad - 24);
      for (let a = 0; a < numArrows; a++) {
        const yPos = wallTop + ((a + 0.5) / numArrows) * wallH;
        const offset = ((particlePhase + a * 0.17) % 1) * arrowSpan;
        const xStart = wallX - arrowSpan - 8;

        // Faint flux vector track
        ctx.strokeStyle = `rgba(255, 107, 44, ${0.2 + 0.35 * fluxRatio})`;
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.moveTo(xStart, yPos);
        ctx.lineTo(wallX - 6, yPos);
        ctx.stroke();

        // Arrowhead at wall
        ctx.fillStyle = `rgba(255, 107, 44, ${0.45 + 0.5 * fluxRatio})`;
        ctx.beginPath();
        ctx.moveTo(wallX - 4, yPos);
        ctx.lineTo(wallX - 11, yPos - 3.5);
        ctx.lineTo(wallX - 11, yPos + 3.5);
        ctx.closePath();
        ctx.fill();

        // Streaming thermal energy particle
        const px = xStart + offset;
        ctx.fillStyle = "#FFF7CC";
        ctx.beginPath();
        ctx.arc(px, yPos, 2.2, 0, Math.PI * 2);
        ctx.fill();
      }

      // 3. Draw 1D Aluminum Plane Wall with Inferno thermal gradient
      const sliceW = wallW / (solver.nx - 1);
      for (let i = 0; i < solver.nx - 1; i++) {
        const tAvg = 0.5 * (solver.u[i] + solver.u[i + 1]);
        const norm = Math.min(1, Math.max(0, tAvg / peakT));
        const idx = Math.round(norm * 255) * 3;
        ctx.fillStyle = `rgb(${lut[idx]}, ${lut[idx + 1]}, ${lut[idx + 2]})`;
        ctx.fillRect(wallX + i * sliceW, wallTop, Math.ceil(sliceW) + 1, wallH);
      }

      // Wall frame border
      ctx.strokeStyle = "rgba(255, 255, 255, 0.22)";
      ctx.lineWidth = 1.25;
      ctx.strokeRect(wallX, wallTop, wallW, wallH);

      // Left hot boundary accent line
      ctx.strokeStyle = "#FF6B2C";
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      ctx.moveTo(wallX, wallTop);
      ctx.lineTo(wallX, wallTop + wallH);
      ctx.stroke();

      // 4. Right Adiabatic Insulation Hatching (x = L, dT/dx = 0)
      const insW = 18;
      ctx.save();
      ctx.beginPath();
      ctx.rect(wallX + wallW, wallTop, insW, wallH);
      ctx.clip();
      ctx.fillStyle = "rgba(255, 255, 255, 0.03)";
      ctx.fillRect(wallX + wallW, wallTop, insW, wallH);
      ctx.strokeStyle = "rgba(148, 153, 168, 0.35)";
      ctx.lineWidth = 1;
      for (let hy = wallTop - insW; hy < wallTop + wallH + insW; hy += 9) {
        ctx.beginPath();
        ctx.moveTo(wallX + wallW, hy);
        ctx.lineTo(wallX + wallW + insW, hy + insW);
        ctx.stroke();
      }
      ctx.restore();
      ctx.strokeStyle = "rgba(148, 153, 168, 0.45)";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(wallX + wallW, wallTop);
      ctx.lineTo(wallX + wallW, wallTop + wallH);
      ctx.stroke();

      // Boundary labels below wall
      ctx.font = '500 11px "JetBrains Mono", monospace';
      ctx.fillStyle = "#FF6B2C";
      ctx.textAlign = "left";
      ctx.fillText(`x = 0.0 m  (q_w = ${Math.round(qNow)} W/m²)`, wallX, wallTop + wallH + 22);

      ctx.fillStyle = "#9499A8";
      ctx.textAlign = "right";
      ctx.fillText("x = 1.0 m  (Adiabatic: ∂T/∂x = 0)", wallX + wallW + insW, wallTop + wallH + 22);

      // 5. Embedded Cyan Sensor Probes (x = 0.3, 0.6, 0.9 m)
      SENSOR_XS.forEach((sx) => {
        const px = wallX + (sx / p.L) * wallW;
        const py = wallTop + wallH * 0.5;
        const tempVal = solver.sampleAt(sx, p.L);

        // Vertical guide from profile to probe
        ctx.strokeStyle = "rgba(34, 211, 238, 0.22)";
        ctx.setLineDash([3, 4]);
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(px, profileTop);
        ctx.lineTo(px, py);
        ctx.stroke();
        ctx.setLineDash([]);

        // Outer pulse ring
        const pulse = 5 + 3 * Math.sin(now * 0.005 + sx * 5);
        ctx.strokeStyle = "rgba(34, 211, 238, 0.45)";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.arc(px, py, pulse, 0, Math.PI * 2);
        ctx.stroke();

        // Core cyan node
        ctx.fillStyle = "#22D3EE";
        ctx.beginPath();
        ctx.arc(px, py, 3.5, 0, Math.PI * 2);
        ctx.fill();

        // Dark scrim readout pill so bright magma never obscures text
        const label = `x=${sx.toFixed(1)}m · ${tempVal.toFixed(1)}°C`;
        ctx.font = '600 10.5px "JetBrains Mono", monospace';
        const tw = ctx.measureText(label).width + 12;
        ctx.fillStyle = "rgba(5, 5, 7, 0.82)";
        ctx.strokeStyle = "rgba(34, 211, 238, 0.45)";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.roundRect(px - tw / 2, py + 12, tw, 20, 4);
        ctx.fill();
        ctx.stroke();

        ctx.fillStyle = "#E0FAFF";
        ctx.textAlign = "center";
        ctx.fillText(label, px, py + 25.5);
      });

      // 6. Live Spatial Temperature Profile T(x, t) Plot Above Wall
      ctx.strokeStyle = "rgba(255, 255, 255, 0.1)";
      ctx.lineWidth = 1;
      ctx.strokeRect(wallX, profileTop, wallW, profileH);

      // Horizontal T gridlines
      ctx.font = '400 10px "JetBrains Mono", monospace';
      ctx.fillStyle = "#5A6070";
      ctx.textAlign = "right";
      for (let g = 0; g <= 3; g++) {
        const frac = g / 3;
        const gy = profileTop + profileH - frac * profileH;
        const tVal = frac * peakT;
        ctx.strokeStyle = "rgba(255, 255, 255, 0.05)";
        ctx.beginPath();
        ctx.moveTo(wallX, gy);
        ctx.lineTo(wallX + wallW, gy);
        ctx.stroke();
        ctx.fillText(`${tVal.toFixed(0)}°C`, wallX - 8, gy + 3);
      }

      // Filled area under curve
      const areaGrad = ctx.createLinearGradient(0, profileTop, 0, profileTop + profileH);
      areaGrad.addColorStop(0, "rgba(255, 107, 44, 0.30)");
      areaGrad.addColorStop(1, "rgba(255, 107, 44, 0.0)");
      ctx.beginPath();
      ctx.moveTo(wallX, profileTop + profileH);
      for (let i = 0; i < solver.nx; i++) {
        const px = wallX + (i / (solver.nx - 1)) * wallW;
        const py = profileTop + profileH - Math.min(1, solver.u[i] / peakT) * profileH;
        ctx.lineTo(px, py);
      }
      ctx.lineTo(wallX + wallW, profileTop + profileH);
      ctx.closePath();
      ctx.fillStyle = areaGrad;
      ctx.fill();

      // Temperature curve stroke
      ctx.strokeStyle = "#FF6B2C";
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      for (let i = 0; i < solver.nx; i++) {
        const px = wallX + (i / (solver.nx - 1)) * wallW;
        const py = profileTop + profileH - Math.min(1, solver.u[i] / peakT) * profileH;
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();

      // Probe dots on the profile curve
      SENSOR_XS.forEach((sx) => {
        const px = wallX + (sx / p.L) * wallW;
        const tempVal = solver.sampleAt(sx, p.L);
        const py = profileTop + profileH - Math.min(1, tempVal / peakT) * profileH;
        ctx.fillStyle = "#22D3EE";
        ctx.beginPath();
        ctx.arc(px, py, 3.5, 0, Math.PI * 2);
        ctx.fill();
      });

      // Profile header label
      ctx.font = '600 10.5px "JetBrains Mono", monospace';
      ctx.fillStyle = "#9499A8";
      ctx.textAlign = "left";
      ctx.fillText("LIVE SPATIAL PROFILE  T(x, t)  [CRANK-NICOLSON 1D]", wallX + 10, profileTop + 16);

      animId = requestAnimationFrame(frame);
    };

    animId = requestAnimationFrame(frame);
    return () => {
      cancelAnimationFrame(animId);
      ro.disconnect();
    };
  }, [drawerOpen]);

  return (
    <div className="relative h-full w-full overflow-hidden bg-[#050507]">
      {/* Full-bleed 60fps Canvas */}
      <canvas ref={canvasRef} className="block h-full w-full" />

      {/* Top-Left HUD: Governing PDE */}
      <div className="hud-glass pointer-events-auto absolute top-4 left-4 rounded-lg px-3.5 py-2.5">
        <div className="font-mono text-[10px] font-semibold tracking-[0.14em] text-[#9499A8] uppercase">
          01 // LIVE PHYSICS INTUITION — DUAL NEUMANN
        </div>
        <div className="mt-1 flex flex-wrap items-center gap-x-4 gap-y-1 text-xs">
          <MathBlock latex={String.raw`\frac{\partial T}{\partial t} = \alpha \frac{\partial^2 T}{\partial x^2}`} />
          <span className="text-white/20">|</span>
          <MathBlock
            latex={String.raw`-k\left.\frac{\partial T}{\partial x}\right|_{0} = q_w(t)`}
            className="text-[#FFB59A]"
          />
          <span className="text-white/20">|</span>
          <MathBlock
            latex={String.raw`\left.\frac{\partial T}{\partial x}\right|_{L} = 0`}
            className="text-[#9499A8]"
          />
        </div>
      </div>

      {/* Top-Right HUD: High-Contrast Scrim Telemetry */}
      <div
        className={`pointer-events-none absolute top-4 flex items-center gap-4 rounded-lg border border-white/10 bg-[#050507]/80 px-4 py-2 backdrop-blur-md transition-all duration-150 ${
          drawerOpen ? "right-[320px]" : "right-16"
        }`}
      >
        <div>
          <div className="font-mono text-[10px] tracking-wider text-[#9499A8] uppercase">Time t</div>
          <div className="font-mono text-base font-bold tabular-nums text-[#F0F1F5]">
            {telemetry.t.toFixed(0)} <span className="text-xs font-normal text-[#9499A8]">s</span>
          </div>
        </div>
        <div className="h-7 w-px bg-white/10" />
        <div>
          <div className="font-mono text-[10px] tracking-wider text-[#9499A8] uppercase">T(0, t)</div>
          <div className="font-mono text-base font-bold tabular-nums text-[#FF6B2C]">
            {telemetry.tLeft.toFixed(2)} <span className="text-xs font-normal text-[#9499A8]">°C</span>
          </div>
        </div>
        <div className="h-7 w-px bg-white/10" />
        <div>
          <div className="font-mono text-[10px] tracking-wider text-[#9499A8] uppercase">Fourier Fo</div>
          <div className="font-mono text-base font-bold tabular-nums text-[#22D3EE]">
            {telemetry.fo.toFixed(3)}
          </div>
        </div>
      </div>

      {/* Bottom-Left HUD: Inferno Colorbar + Playback Pill */}
      <div className="hud-glass absolute bottom-4 left-4 flex items-center gap-4 rounded-full px-4 py-2">
        <button
          onClick={() => setPlaying((p) => !p)}
          className="flex h-7 w-7 items-center justify-center rounded-full bg-[#FF6B2C] text-[#050507] transition hover:brightness-110"
          title={playing ? "Pause" : "Play"}
        >
          {playing ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5 translate-x-px" />}
        </button>
        <button
          onClick={handleReset}
          className="flex h-7 w-7 items-center justify-center rounded-full border border-white/15 text-[#F0F1F5] transition hover:bg-white/10"
          title="Reset to t = 0"
        >
          <RotateCcw className="h-3.5 w-3.5" />
        </button>

        <div className="flex items-center gap-1 font-mono text-[11px]">
          {[30, 120, 300].map((spd) => (
            <button
              key={spd}
              onClick={() => setSpeed(spd)}
              className={`rounded px-2 py-0.5 tabular-nums transition ${
                speed === spd
                  ? "bg-white/15 text-[#F0F1F5]"
                  : "text-[#9499A8] hover:text-[#F0F1F5]"
              }`}
            >
              {spd}×
            </button>
          ))}
        </div>

        <div className="h-5 w-px bg-white/10" />

        <div className="flex items-center gap-2">
          <span className="font-mono text-[10px] text-[#9499A8]">0°C</span>
          <div
            className="h-2.5 w-28 rounded-full border border-white/15"
            style={{ background: colormapGradientCSS("inferno") }}
          />
          <span className="font-mono text-[10px] tabular-nums text-[#FFF7CC]">
            {Math.max(30, telemetry.tLeft * 1.15).toFixed(0)}°C
          </span>
        </div>
      </div>

      {/* Drawer Toggle Button when collapsed */}
      {!drawerOpen && (
        <button
          onClick={() => setDrawerOpen(true)}
          className="hud-glass absolute top-4 right-4 flex h-9 w-9 items-center justify-center rounded-lg text-[#F0F1F5] transition hover:bg-white/10"
          title="Open Physics Controls"
        >
          <SlidersHorizontal className="h-4 w-4" />
        </button>
      )}

      {/* Right Collapsible HUD Inspector */}
      {drawerOpen && (
        <aside className="hud-glass absolute top-4 right-4 bottom-4 flex w-[296px] flex-col rounded-lg p-4">
          <div className="flex items-center justify-between border-b border-white/10 pb-2.5">
            <span className="font-mono text-[11px] font-semibold tracking-[0.12em] text-[#F0F1F5] uppercase">
              Physics Parameters
            </span>
            <button
              onClick={() => setDrawerOpen(false)}
              className="rounded p-1 text-[#9499A8] transition hover:bg-white/10 hover:text-[#F0F1F5]"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          </div>

          <div className="mt-3.5 flex-1 space-y-4 overflow-y-auto pr-1">
            {/* Material Presets */}
            <div>
              <label className="font-mono text-[10px] tracking-wider text-[#9499A8] uppercase">
                Material Preset
              </label>
              <div className="mt-1.5 grid grid-cols-2 gap-1.5">
                {MATERIAL_PRESETS.map((m) => (
                  <button
                    key={m.id}
                    onClick={() => applyMaterial(m.id)}
                    className={`rounded-md border px-2.5 py-1.5 text-left text-xs transition ${
                      materialId === m.id
                        ? "border-[#FF6B2C]/70 bg-[#FF6B2C]/15 text-[#F0F1F5]"
                        : "border-white/10 bg-white/[0.02] text-[#9499A8] hover:border-white/20 hover:text-[#F0F1F5]"
                    }`}
                  >
                    <div className="font-medium leading-tight">{m.name}</div>
                  </button>
                ))}
              </div>
            </div>

            {/* Flux Mode */}
            <div>
              <label className="font-mono text-[10px] tracking-wider text-[#9499A8] uppercase">
                Left Boundary Flux q_w(t)
              </label>
              <div className="mt-1.5 grid grid-cols-3 gap-1 rounded-md border border-white/10 bg-[#050507]/60 p-1 font-mono text-[11px]">
                {(["constant", "linear", "sinusoidal"] as FluxMode[]).map((mode) => (
                  <button
                    key={mode}
                    onClick={() => {
                      setFluxMode(mode);
                      handleReset();
                    }}
                    className={`rounded py-1 capitalize transition ${
                      fluxMode === mode
                        ? "bg-[#FF6B2C] font-semibold text-[#050507]"
                        : "text-[#9499A8] hover:text-[#F0F1F5]"
                    }`}
                  >
                    {mode === "sinusoidal" ? "Sine" : mode}
                  </button>
                ))}
              </div>
            </div>

            {/* Alpha Slider */}
            <div>
              <div className="flex items-baseline justify-between">
                <span className="text-xs text-[#9499A8]">Thermal Diffusivity (α)</span>
                <span className="font-mono text-xs font-semibold tabular-nums text-[#F0F1F5]">
                  {(alpha * 1e5).toFixed(3)} × 10⁻⁵ m²/s
                </span>
              </div>
              <input
                type="range"
                className="pinn-slider mt-2"
                min={0.5e-5}
                max={20e-5}
                step={0.1e-5}
                value={alpha}
                onChange={(e) => {
                  setMaterialId("custom");
                  setAlpha(parseFloat(e.target.value));
                }}
              />
              <div className="mt-1 flex justify-between font-mono text-[10px] text-[#5A6070]">
                <span>0.5e-5</span>
                <span>Al: 9.868e-5</span>
                <span>20e-5</span>
              </div>
            </div>

            {/* Heat Flux q0 Slider */}
            <div>
              <div className="flex items-baseline justify-between">
                <span className="text-xs text-[#9499A8]">Base Heat Flux (q₀)</span>
                <span className="font-mono text-xs font-semibold tabular-nums text-[#FF6B2C]">
                  {q0.toLocaleString()} W/m²
                </span>
              </div>
              <input
                type="range"
                className="pinn-slider mt-2"
                min={2000}
                max={25000}
                step={500}
                value={q0}
                onChange={(e) => setQ0(parseFloat(e.target.value))}
              />
              <div className="mt-1 flex justify-between font-mono text-[10px] text-[#5A6070]">
                <span>2 kW/m²</span>
                <span>Paper: 10 kW/m²</span>
                <span>25 kW/m²</span>
              </div>
            </div>

            {/* Conductivity k Slider */}
            <div>
              <div className="flex items-baseline justify-between">
                <span className="text-xs text-[#9499A8]">Conductivity (k)</span>
                <span className="font-mono text-xs font-semibold tabular-nums text-[#F0F1F5]">
                  {kCond.toFixed(0)} W/(m·K)
                </span>
              </div>
              <input
                type="range"
                className="pinn-slider mt-2"
                min={20}
                max={420}
                step={5}
                value={kCond}
                onChange={(e) => {
                  setMaterialId("custom");
                  setKCond(parseFloat(e.target.value));
                }}
              />
            </div>

            {/* Embedded Sensor Telemetry Summary */}
            <div className="rounded-md border border-white/10 bg-[#050507]/60 p-3">
              <div className="font-mono text-[10px] font-semibold tracking-wider text-[#22D3EE] uppercase">
                Embedded Sensor Probes
              </div>
              <div className="mt-2 space-y-1.5 font-mono text-xs tabular-nums">
                {SENSOR_XS.map((sx, idx) => (
                  <div key={sx} className="flex items-center justify-between">
                    <span className="text-[#9499A8]">Probe x = {sx.toFixed(1)} m</span>
                    <span className="font-semibold text-[#F0F1F5]">
                      {telemetry.probes[idx].toFixed(2)} °C
                    </span>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </aside>
      )}
    </div>
  );
}
