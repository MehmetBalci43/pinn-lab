import { useEffect, useRef, useState } from "react";
import { MathBlock } from "../core/components/MathBlock";
import { useLang } from "../core/i18n";
import { getColormapLUT } from "../core/utils/colormaps";
import { CrankNicolsonHeat1D, HeatSimParams } from "../modules/m01-heat-1d/heatSolver";
import { DeepDiveToggle } from "./DeepDiveToggle";

interface Chapter1Props {
  isActive: boolean;
}

/**
 * Bölüm 1: Isı Denklemi Aslında Ne Diyor?
 * One glowing 1D thermal wall + live T(x) curve + ONLY 2 minimal sliders (α and q_w).
 */
export function Chapter1HeatLaw({ isActive }: Chapter1Props) {
  const { t, lang } = useLang();
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const solverRef = useRef<CrankNicolsonHeat1D>(new CrankNicolsonHeat1D(121, 1.0));
  const isActiveRef = useRef(isActive);
  isActiveRef.current = isActive;
  const langRef = useRef(lang);
  langRef.current = lang;

  const [alpha, setAlpha] = useState(9.868e-5);
  const [q0, setQ0] = useState(10000);

  const paramsRef = useRef<HeatSimParams>({
    L: 1.0,
    alpha,
    k: 237.0,
    q0,
    q1: 0,
    fluxMode: "constant",
    omega: 0,
  });

  useEffect(() => {
    paramsRef.current = {
      ...paramsRef.current,
      alpha,
      q0,
    };
  }, [alpha, q0]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const lut = getColormapLUT("inferno");
    let animId = 0;
    let lastTs = performance.now();
    let phase = 0;

    const frame = (now: number) => {
      const dtReal = Math.min(0.05, (now - lastTs) / 1000);
      lastTs = now;

      if (!isActiveRef.current) {
        animId = requestAnimationFrame(frame);
        return;
      }

      const w = canvas.clientWidth;
      const h = canvas.clientHeight;
      if (w <= 0 || h <= 0) {
        animId = requestAnimationFrame(frame);
        return;
      }

      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      if (canvas.width !== Math.floor(w * dpr) || canvas.height !== Math.floor(h * dpr)) {
        canvas.width = Math.floor(w * dpr);
        canvas.height = Math.floor(h * dpr);
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      }

      const solver = solverRef.current;
      const p = paramsRef.current;

      // Advance smoothly (~140 sim-seconds per real second, looping at 3600s)
      const substeps = 4;
      const subDt = (dtReal * 140) / substeps;
      for (let s = 0; s < substeps; s++) {
        if (solver.t + subDt > 3600) solver.reset();
        solver.step(subDt, p);
      }
      phase += dtReal * (1.2 + (p.q0 / 20000) * 1.5);

      ctx.fillStyle = "#09090b";
      ctx.fillRect(0, 0, w, h);

      const padL = 56;
      const padR = 28;
      const wallW = Math.max(200, w - padL - padR);
      const curveTop = 18;
      const curveH = Math.floor(h * 0.44);
      const wallTop = curveTop + curveH + 26;
      const wallH = Math.max(84, h - wallTop - 32);

      const peakT = Math.max(30, solver.u[0] * 1.15);

      // Subtle radiant glow at left heated edge
      const glow = ctx.createRadialGradient(
        padL,
        wallTop + wallH / 2,
        8,
        padL,
        wallTop + wallH / 2,
        wallH * 1.1
      );
      const fluxStrength = Math.min(1.2, p.q0 / 16000);
      glow.addColorStop(0, `rgba(255, 107, 44, ${0.26 * fluxStrength})`);
      glow.addColorStop(1, "rgba(9, 9, 11, 0)");
      ctx.fillStyle = glow;
      ctx.fillRect(0, wallTop - 40, wallH * 1.6, wallH + 80);

      // Minimal animated heat particles entering x = 0
      for (let a = 0; a < 4; a++) {
        const yPos = wallTop + ((a + 0.5) / 4) * wallH;
        const px = 10 + ((phase + a * 0.25) % 1) * (padL - 18);
        ctx.fillStyle = "rgba(255, 247, 204, 0.85)";
        ctx.beginPath();
        ctx.arc(px, yPos, 2.2, 0, Math.PI * 2);
        ctx.fill();
      }

      // Live T(x) curve above wall
      const grad = ctx.createLinearGradient(0, curveTop, 0, curveTop + curveH);
      grad.addColorStop(0, "rgba(255, 107, 44, 0.26)");
      grad.addColorStop(1, "rgba(255, 107, 44, 0)");
      ctx.beginPath();
      ctx.moveTo(padL, curveTop + curveH);
      for (let i = 0; i < solver.nx; i++) {
        const x = padL + (i / (solver.nx - 1)) * wallW;
        const y = curveTop + curveH - Math.min(1, solver.u[i] / peakT) * curveH;
        ctx.lineTo(x, y);
      }
      ctx.lineTo(padL + wallW, curveTop + curveH);
      ctx.closePath();
      ctx.fillStyle = grad;
      ctx.fill();

      ctx.strokeStyle = "#FF6B2C";
      ctx.lineWidth = 2.6;
      ctx.beginPath();
      for (let i = 0; i < solver.nx; i++) {
        const x = padL + (i / (solver.nx - 1)) * wallW;
        const y = curveTop + curveH - Math.min(1, solver.u[i] / peakT) * curveH;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();

      // Subtle curve baseline & peak label
      ctx.strokeStyle = "rgba(255,255,255,0.08)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(padL, curveTop + curveH);
      ctx.lineTo(padL + wallW, curveTop + curveH);
      ctx.stroke();

      ctx.font = '500 11px "JetBrains Mono", monospace';
      ctx.fillStyle = "#a1a1aa";
      ctx.textAlign = "left";
      ctx.fillText(`T(0) = ${solver.u[0].toFixed(1)}°C`, padL + 6, curveTop + 14);
      ctx.textAlign = "right";
      ctx.fillStyle = "#71717a";
      ctx.fillText(`t = ${solver.t.toFixed(0)} s`, padL + wallW, curveTop + 14);

      // Glowing 1D Inferno thermal wall
      const sliceW = wallW / (solver.nx - 1);
      for (let i = 0; i < solver.nx - 1; i++) {
        const tAvg = 0.5 * (solver.u[i] + solver.u[i + 1]);
        const norm = Math.min(1, Math.max(0, tAvg / peakT));
        const idx = Math.round(norm * 255) * 3;
        ctx.fillStyle = `rgb(${lut[idx]}, ${lut[idx + 1]}, ${lut[idx + 2]})`;
        ctx.fillRect(padL + i * sliceW, wallTop, Math.ceil(sliceW) + 1, wallH);
      }

      // Crisp left heat line & right insulated edge
      ctx.fillStyle = "#FF6B2C";
      ctx.fillRect(padL - 2, wallTop, 3, wallH);
      ctx.fillStyle = "rgba(255,255,255,0.22)";
      ctx.fillRect(padL + wallW, wallTop, 2, wallH);

      // Minimal bottom labels
      ctx.font = '400 11px "JetBrains Mono", monospace';
      ctx.fillStyle = "#FF6B2C";
      ctx.textAlign = "left";
      ctx.fillText(
        langRef.current === "en" ? "x = 0 m · Heat Flux (q_w)" : "x = 0 m · Isı Akısı (q_w)",
        padL,
        wallTop + wallH + 20
      );
      ctx.fillStyle = "#71717a";
      ctx.textAlign = "right";
      ctx.fillText(
        langRef.current === "en" ? "x = 1 m · Insulated" : "x = 1 m · Yalıtımlı",
        padL + wallW,
        wallTop + wallH + 20
      );

      animId = requestAnimationFrame(frame);
    };

    animId = requestAnimationFrame(frame);
    return () => cancelAnimationFrame(animId);
  }, []);

  return (
    <div className="flex flex-col">
      {/* Chapter Header & Single-Sentence Insight */}
      <div className="mb-8 max-w-2xl">
        <div className="font-mono text-xs tracking-[0.16em] text-[#FF6B2C] uppercase">
          {t("Chapter 01", "Bölüm 01")}
        </div>
        <h1 className="mt-2 text-2xl font-semibold tracking-tight text-zinc-100 sm:text-3xl">
          {t("What Does the Heat Equation Actually Say?", "Isı Denklemi Aslında Ne Diyor?")}
        </h1>
        <p className="mt-3 text-base leading-relaxed text-zinc-400">
          {t(
            "How fast a point heats up depends on how different its temperature is from its neighbors.",
            "Bir noktanın ısınma hızı, komşularından ne kadar farklı olduğuna bağlıdır."
          )}
        </p>
        <div className="mt-4 inline-block text-lg text-zinc-100">
          <MathBlock
            latex={String.raw`\frac{\partial T}{\partial t} = \alpha \frac{\partial^2 T}{\partial x^2}`}
          />
        </div>
      </div>

      {/* Breathing 1D Thermal Wall Canvas */}
      <canvas ref={canvasRef} className="h-[310px] w-full" />

      {/* ONLY 2 Minimal Sliders */}
      <div className="mt-8 grid grid-cols-1 gap-8 sm:grid-cols-2">
        <div>
          <div className="flex items-baseline justify-between text-sm">
            <span className="text-zinc-300">
              {t("Diffusivity", "Difüzivite")} (<MathBlock latex={String.raw`\alpha`} />)
            </span>
            <span className="font-mono text-xs tabular-nums text-zinc-400">
              {(alpha * 1e5).toFixed(2)} × 10⁻⁵ m²/s
            </span>
          </div>
          <input
            type="range"
            className="essay-slider mt-3"
            min={1e-5}
            max={20e-5}
            step={0.2e-5}
            value={alpha}
            onChange={(e) => setAlpha(parseFloat(e.target.value))}
          />
        </div>

        <div>
          <div className="flex items-baseline justify-between text-sm">
            <span className="text-zinc-300">
              {t("Heat Flux", "Isı Akısı")} (<MathBlock latex={String.raw`q_w`} />)
            </span>
            <span className="font-mono text-xs tabular-nums text-[#FF6B2C]">
              {q0.toLocaleString("en-US")} W/m²
            </span>
          </div>
          <input
            type="range"
            className="essay-slider mt-3"
            min={2000}
            max={22000}
            step={500}
            value={q0}
            onChange={(e) => setQ0(parseFloat(e.target.value))}
          />
        </div>
      </div>

      <DeepDiveToggle>
        <p>
          <strong className="text-zinc-200">
            {t("Dual Neumann Boundary Conditions:", "Dual Neumann Sınır Koşulları:")}
          </strong>{" "}
          {t(
            "We model a 1 m aluminum wall (k = 237 W/m·K, α = 9.868×10⁻⁵ m²/s) starting at 0 °C. Heat enters at x = 0 with flux q_w (−k ∂T/∂x = q_w), while x = L is thermally insulated (∂T/∂x = 0).",
            "Başlangıçta 0 °C olan 1 metrelik alüminyum duvar (k = 237 W/m·K, α = 9.868×10⁻⁵ m²/s) modellenir. Sol sınırdan (x = 0) q_w ısı akısı girer (−k ∂T/∂x = q_w), sağ sınır (x = L) ise yalıtımlıdır (∂T/∂x = 0)."
          )}
        </p>
        <p>
          <strong className="text-zinc-200">
            {t("Live solver vs. exact solution:", "Canlı çözücü ve analitik çözüm:")}
          </strong>{" "}
          {t(
            "This 60 FPS canvas runs an implicit 1D Crank-Nicolson finite-difference solver in TypeScript. For PINN ground truth, our Python engine evaluates the exact Green's function series with closed-form Bernoulli acceleration to remove O(1/N) truncation error at x = 0.",
            "Bu 60 FPS tuval TypeScript'te yazılmış örtük 1D Crank-Nicolson çözücüsüyle çalışır. PINN referans verisinde ise Python motorumuz Green fonksiyonu serisindeki O(1/N) kesme hatasını kapalı-form Bernoulli toplamıyla giderir."
          )}
        </p>
      </DeepDiveToggle>
    </div>
  );
}
