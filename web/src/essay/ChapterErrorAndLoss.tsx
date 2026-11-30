import { useEffect, useMemo, useRef, useState } from "react";
import { useLang } from "../core/i18n";
import { LoadedExperiment, readFieldSlice } from "../core/types/experiment";
import { colormapGradientCSS, getColormapLUT } from "../core/utils/colormaps";
import { DeepDiveToggle } from "./DeepDiveToggle";

interface ChapterErrorAndLossProps {
  experiment: LoadedExperiment;
  isActive: boolean;
}

const COMP_COLORS: Record<string, string> = {
  total: "#f4f4f5",
  data: "#22D3EE",
  pde: "#FF6B2C",
  lbc: "#E11D48",
};

/**
 * Bölüm 07: 2D Hata Haritası & Log₁₀ Kayıp Dinamiği
 * Obeys the 1-focal-visual rule by toggling cleanly between the full (x,t) error
 * contour (Billah et al. Fig. 5) and the Log10 loss drop at the L-BFGS handoff.
 */
export function ChapterErrorAndLoss({ experiment, isActive }: ChapterErrorAndLossProps) {
  const { t } = useLang();
  const [view, setView] = useState<"heatmap" | "loss">("heatmap");
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  const { bundle, buffer, exactField } = experiment;
  const tAxis = bundle.axes[0];
  const xAxis = bundle.axes[1];
  const nt = tAxis.size;
  const nx = xAxis.size;

  const finalSnap = bundle.binary.snapshots[bundle.binary.snapshots.length - 1];
  const predField = useMemo(
    () => readFieldSlice(buffer, finalSnap.pred_slice),
    [buffer, finalSnap]
  );

  const { errField, maxErr } = useMemo(() => {
    const out = new Float32Array(nt * nx);
    let peak = 0.05;
    for (let i = 0; i < out.length; i++) {
      const e = Math.abs(exactField[i] - predField[i]);
      out[i] = e;
      if (e > peak) peak = e;
    }
    return { errField: out, maxErr: peak };
  }, [exactField, predField, nt, nx]);

  // Draw 2D Error Heatmap Canvas
  useEffect(() => {
    if (view !== "heatmap" || !isActive) return;
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const lut = getColormapLUT("magma-error");
    const offscreen = document.createElement("canvas");
    offscreen.width = nx;
    offscreen.height = nt;
    const octx = offscreen.getContext("2d");
    if (!octx) return;
    const img = octx.createImageData(nx, nt);

    for (let ti = 0; ti < nt; ti++) {
      const rowY = nt - 1 - ti;
      for (let xi = 0; xi < nx; xi++) {
        const norm = Math.min(1, errField[ti * nx + xi] / Math.max(1e-6, maxErr));
        const li = Math.round(norm * 255) * 3;
        const pi = (rowY * nx + xi) * 4;
        img.data[pi] = lut[li];
        img.data[pi + 1] = lut[li + 1];
        img.data[pi + 2] = lut[li + 2];
        img.data[pi + 3] = 255;
      }
    }
    octx.putImageData(img, 0, 0);

    const draw = () => {
      const w = canvas.clientWidth;
      const h = canvas.clientHeight;
      if (w <= 0 || h <= 0) return;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      canvas.width = Math.floor(w * dpr);
      canvas.height = Math.floor(h * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.imageSmoothingEnabled = true;
      ctx.drawImage(offscreen, 0, 0, w, h);
    };

    draw();
    const ro = new ResizeObserver(draw);
    ro.observe(canvas);
    return () => ro.disconnect();
  }, [view, isActive, errField, maxErr, nx, nt]);

  // Log10 Loss SVG calculation
  const { steps, total, components, phase } = bundle.history;
  const maxStep = Math.max(1, steps[steps.length - 1] ?? 1);
  const lbfgsIdx = phase.findIndex((p) => p === "lbfgs");
  const lbfgsStep = lbfgsIdx >= 0 ? steps[lbfgsIdx] : null;

  const { minLog, maxLog } = useMemo(() => {
    const vals: number[] = [];
    total.forEach((v) => v > 0 && vals.push(Math.log10(v)));
    ["data", "pde", "lbc"].forEach((k) =>
      (components[k] ?? []).forEach((v) => v > 0 && vals.push(Math.log10(v)))
    );
    return {
      minLog: Math.floor(Math.min(...vals, -4)),
      maxLog: Math.ceil(Math.max(...vals, 0)),
    };
  }, [total, components]);

  const W = 760;
  const H = 290;
  const pad = { top: 20, right: 20, bottom: 34, left: 54 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;
  const toX = (s: number) => pad.left + (s / maxStep) * plotW;
  const toY = (v: number) => {
    const lv = Math.min(maxLog, Math.max(minLog, Math.log10(Math.max(1e-12, v))));
    return pad.top + plotH * (1 - (lv - minLog) / Math.max(1e-6, maxLog - minLog));
  };
  const makePath = (arr: number[]) =>
    arr.map((v, i) => `${i === 0 ? "M" : "L"}${toX(steps[i]).toFixed(1)},${toY(v).toFixed(1)}`).join(" ");

  return (
    <div className="flex flex-col">
      <div className="mb-6 flex flex-wrap items-end justify-between gap-4">
        <div className="max-w-2xl">
          <div className="font-mono text-xs tracking-[0.16em] text-[#FF6B2C] uppercase">
            {t("Chapter 08", "Bölüm 08")}
          </div>
          <h1 className="mt-2 text-2xl font-semibold tracking-tight text-zinc-100 sm:text-3xl">
            {t("Where Does Error Live? How Does Loss Drop?", "Hata Nerede Birikiyor? Kayıp Nasıl Düşüyor?")}
          </h1>
          <p className="mt-3 text-base leading-relaxed text-zinc-400">
            {view === "heatmap"
              ? t(
                  "Across the entire (x, t) domain, absolute temperature error is near zero — peaking only slightly at the impulsive thermal shock corner (t = 0, x = 0), matching Billah et al. Fig. 5.",
                  "Tüm duvar ve zaman boyunca (x, t) mutlak sıcaklık hatası neredeyse sıfırdır; sadece t=0, x=0 köşesindeki ani ısı şokunda hafif bir parlama görülür (Makale Fig. 5)."
                )
              : t(
                  "On a log₁₀ scale, right where Adam plateaus, L-BFGS kicks in with second-order curvature and drops the loss by another order of magnitude.",
                  "Logaritmik kayıp grafiğinde Adam'ın düzleştiği yerde L-BFGS devreye girip ikinci derece eğrilik bilgisiyle kaybı bir basamak daha aşağı indirir."
                )}
          </p>
        </div>

        <div className="flex items-center gap-1 rounded-full border border-white/10 bg-white/[0.03] p-1 font-mono text-xs">
          <button
            onClick={() => setView("heatmap")}
            className={`rounded-full px-3.5 py-1.5 transition ${
              view === "heatmap"
                ? "bg-[#FF6B2C] font-semibold text-[#09090b]"
                : "text-zinc-400 hover:text-zinc-100"
            }`}
          >
            {t("2D Error Map", "2D Hata Haritası")}
          </button>
          <button
            onClick={() => setView("loss")}
            className={`rounded-full px-3.5 py-1.5 transition ${
              view === "loss"
                ? "bg-[#FF6B2C] font-semibold text-[#09090b]"
                : "text-zinc-400 hover:text-zinc-100"
            }`}
          >
            {t("Log₁₀ Loss Curve", "Log₁₀ Kayıp Eğrisi")}
          </button>
        </div>
      </div>

      {view === "heatmap" ? (
        <div className="flex flex-col">
          <div className="flex items-stretch gap-3">
            <div className="flex flex-col justify-between py-1 text-right font-mono text-[11px] tabular-nums text-zinc-500">
              <span>3600 s</span>
              <span>1800 s</span>
              <span>0 s</span>
            </div>
            <canvas
              ref={canvasRef}
              className="h-[275px] flex-1 rounded-md border border-white/10"
            />
            <div className="flex items-stretch gap-2">
              <div
                className="w-3 rounded-sm border border-white/15"
                style={{ background: colormapGradientCSS("magma-error", "to top") }}
              />
              <div className="flex flex-col justify-between font-mono text-[11px] tabular-nums text-zinc-400">
                <span>{maxErr.toFixed(2)}°C</span>
                <span>{(maxErr * 0.5).toFixed(2)}°C</span>
                <span>0.00°C</span>
              </div>
            </div>
          </div>
          <div className="mt-2 flex justify-between pl-14 pr-16 font-mono text-[11px] text-zinc-500">
            <span>{t("x = 0.0 m (Heat Flux)", "x = 0.0 m (Isı Akısı)")}</span>
            <span>
              {t(
                `Field L₂ Error: ${(finalSnap.l2_relative_error * 100).toFixed(2)}%`,
                `Alan L₂ Hatası: %${(finalSnap.l2_relative_error * 100).toFixed(2)}`
              )}
            </span>
            <span>{t("x = 1.0 m (Insulated)", "x = 1.0 m (Yalıtımlı)")}</span>
          </div>
        </div>
      ) : (
        <div>
          <div className="mb-2 flex items-center gap-5 font-mono text-xs text-zinc-400">
            {Object.entries(COMP_COLORS).map(([k, col]) => (
              <span key={k} className="flex items-center gap-1.5 uppercase">
                <span className="inline-block h-2 w-2 rounded-full" style={{ backgroundColor: col }} />
                {k}
              </span>
            ))}
          </div>
          <svg viewBox={`0 0 ${W} ${H}`} className="w-full overflow-visible">
            {Array.from({ length: maxLog - minLog + 1 }, (_, i) => minLog + i).map((e) => {
              const y = toY(Math.pow(10, e));
              return (
                <g key={e}>
                  <line x1={pad.left} x2={W - pad.right} y1={y} y2={y} stroke="rgba(255,255,255,0.06)" />
                  <text x={pad.left - 10} y={y + 3.5} textAnchor="end" fill="#71717a" fontSize="10.5" fontFamily="JetBrains Mono, monospace">
                    10^{e}
                  </text>
                </g>
              );
            })}

            {lbfgsStep !== null && (
              <g>
                <line
                  x1={toX(lbfgsStep)}
                  x2={toX(lbfgsStep)}
                  y1={pad.top}
                  y2={pad.top + plotH}
                  stroke="#34D399"
                  strokeWidth="1.5"
                  strokeDasharray="5 4"
                />
                <text x={toX(lbfgsStep) + 8} y={pad.top + 14} fill="#34D399" fontSize="11" fontFamily="JetBrains Mono, monospace">
                  Adam → L-BFGS
                </text>
              </g>
            )}

            {["data", "pde", "lbc"].map(
              (k) =>
                components[k] && (
                  <path
                    key={k}
                    d={makePath(components[k])}
                    fill="none"
                    stroke={COMP_COLORS[k]}
                    strokeWidth="1.7"
                    opacity="0.85"
                  />
                )
            )}
            <path d={makePath(total)} fill="none" stroke={COMP_COLORS.total} strokeWidth="2.4" />

            {[0, 0.5, 1].map((f) => {
              const s = Math.round(f * maxStep);
              return (
                <text key={f} x={toX(s)} y={H - 8} textAnchor="middle" fill="#71717a" fontSize="10.5" fontFamily="JetBrains Mono, monospace">
                  {s.toLocaleString()} {t("steps", "adım")}
                </text>
              );
            })}
          </svg>
        </div>
      )}

      <DeepDiveToggle>
        <p>
          <strong className="text-zinc-200">
            {t("Why does error peak at (t = 0, x = 0)?", "Hata neden tam (t = 0, x = 0) köşesinde pik yapar?")}
          </strong>{" "}
          {t(
            "At t = 0⁺, heat flux jumps discontinuously from 0 to 10,000 W/m², producing a √t singularity in T(0, t) with infinite initial ∂T/∂t. Smooth tanh networks slightly round off this sharp corner (max |Δ| ≈ 2.3 °C at that single corner, while domain-wide L₂ error stays 0.72%).",
            "t = 0⁺ anında ısı akısı 0'dan 10.000 W/m²'ye kesikli olarak sıçrar; bu da T(0, t)'de sonsuz başlangıç türevli bir √t tekilliği yaratır. Pürüzsüz tanh ağları bu keskin köşeyi hafifçe yuvarlatır (tekil pik ~2.3 °C, tüm alan L₂ hatası %0.72)."
          )}
        </p>
      </DeepDiveToggle>
    </div>
  );
}
