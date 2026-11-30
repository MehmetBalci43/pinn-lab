import { useEffect, useState } from "react";
import { MathBlock } from "../core/components/MathBlock";
import { useLang } from "../core/i18n";
import { LoadedExperiment } from "../core/types/experiment";
import { DeepDiveToggle } from "./DeepDiveToggle";
import { PlayScrubber } from "./PlayScrubber";

interface Chapter4Props {
  experiment: LoadedExperiment;
  isActive: boolean;
}

function fmtVal(val: number): string {
  if (Math.abs(val) > 0 && Math.abs(val) < 1e-2) {
    return val.toExponential(3);
  }
  return val.toFixed(0);
}

/**
 * Bölüm 4: Görünmeyeni Keşfetmek (Ters Problem & L-BFGS)
 * Clean, frameless side-by-side α and q_w convergence curves + green L-BFGS transition + ONE PlayScrubber.
 */
export function Chapter4InverseDiscovery({ experiment, isActive }: Chapter4Props) {
  const { t } = useLang();
  const { bundle } = experiment;
  const snapshots = bundle.binary.snapshots;
  const steps = bundle.history.steps;
  const phase = bundle.history.phase;

  const [idx, setIdx] = useState(0);
  const [playing, setPlaying] = useState(false);

  useEffect(() => {
    if (!isActive) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.code === "Space" && e.target === document.body) {
        e.preventDefault();
        setPlaying((p) => !p);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [isActive]);

  useEffect(() => {
    if (!playing || !isActive) return;
    const maxIdx = snapshots.length - 1;
    const id = window.setInterval(() => {
      setIdx((prev) => {
        if (prev >= maxIdx) {
          setPlaying(false);
          return maxIdx;
        }
        return prev + 1;
      });
    }, 110);
    return () => window.clearInterval(id);
  }, [playing, isActive, snapshots.length]);

  const activeSnap = snapshots[idx] ?? snapshots[0];
  const activeStep = activeSnap.step;
  const maxStep = Math.max(1, steps[steps.length - 1] ?? 1);
  const lbfgsIdx = phase.findIndex((p) => p === "lbfgs");
  const lbfgsStep = lbfgsIdx >= 0 ? steps[lbfgsIdx] : null;

  return (
    <div className="flex flex-col">
      <div className="mb-8 max-w-2xl">
        <div className="font-mono text-xs tracking-[0.16em] text-[#FF6B2C] uppercase">
          {t("Chapter 07", "Bölüm 07")}
        </div>
        <h1 className="mt-2 text-2xl font-semibold tracking-tight text-zinc-100 sm:text-3xl">
          {t("Discovering the Unknown: Inverse Problem & L-BFGS", "Görünmeyeni Keşfetmek: Ters Problem & L-BFGS")}
        </h1>
        <p className="mt-3 text-base leading-relaxed text-zinc-400">
          {t(
            "While learning the temperature field, the network simultaneously discovers unknown",
            "Ağ sıcaklığı öğrenirken, bilinmeyen"
          )}{" "}
          <MathBlock latex="\alpha" /> {t("and", "ve")} <MathBlock latex="q_w" />{" "}
          {t(
            "values. Watch how switching from Adam to L-BFGS",
            "değerlerini de aynı anda keşfeder. Adam'dan L-BFGS'e geçildiği an"
          )}{" "}
          (<span className="text-[#34D399]">{t("green line", "yeşil çizgi")}</span>){" "}
          {t("locks straight onto the true target.", "hedefe nasıl kilitlendiğine bak.")}
        </p>
      </div>

      {/* Side-by-side frameless convergence plots */}
      <div className="grid grid-cols-1 gap-10 md:grid-cols-2">
        {bundle.inverse_params.map((p) => {
          const allVals = [...p.history, p.true_value];
          const minV = Math.min(...allVals);
          const maxV = Math.max(...allVals);
          const padSpan = Math.max((maxV - minV) * 0.16, Math.abs(p.true_value) * 0.1);
          const yMin = minV - padSpan;
          const yMax = maxV + padSpan;

          const W = 380;
          const H = 220;
          const pad = { top: 18, right: 14, bottom: 28, left: 60 };
          const plotW = W - pad.left - pad.right;
          const plotH = H - pad.top - pad.bottom;

          const toX = (s: number) => pad.left + (s / maxStep) * plotW;
          const toY = (v: number) =>
            pad.top + plotH * (1 - (v - yMin) / Math.max(1e-12, yMax - yMin));

          // Draw trajectory ONLY up to current activeStep so it reveals live as you play!
          const visiblePts: string[] = [];
          for (let i = 0; i < steps.length; i++) {
            if (steps[i] <= activeStep) {
              visiblePts.push(
                `${visiblePts.length === 0 ? "M" : "L"}${toX(steps[i]).toFixed(1)},${toY(
                  p.history[i]
                ).toFixed(1)}`
              );
            }
          }
          const fullGhostPath = p.history
            .map(
              (v, i) =>
                `${i === 0 ? "M" : "L"}${toX(steps[i]).toFixed(1)},${toY(v).toFixed(1)}`
            )
            .join(" ");

          const curVal = activeSnap.params[p.name] ?? p.final_value;
          const curErr = (Math.abs(curVal - p.true_value) / Math.abs(p.true_value)) * 100;

          return (
            <div key={p.name}>
              <div className="mb-2 flex items-baseline justify-between">
                <div className="text-sm font-medium text-zinc-200">
                  {p.name === "alpha"
                    ? t("Thermal Diffusivity", "Termal Difüzivite")
                    : t("Left Wall Heat Flux", "Sol Duvar Isı Akısı")}{" "}
                  <span className="font-mono text-xs text-zinc-500">({p.unit})</span>
                </div>
                <div className="flex items-baseline gap-2 font-mono text-xs tabular-nums">
                  <span className="font-semibold text-[#FF6B2C]">{fmtVal(curVal)}</span>
                  <span
                    className={
                      curErr < 1
                        ? "text-[#34D399]"
                        : curErr < 5
                          ? "text-amber-400"
                          : "text-zinc-500"
                    }
                  >
                    {t(`${curErr.toFixed(2)}% err`, `%${curErr.toFixed(2)} hata`)}
                  </span>
                </div>
              </div>

              <svg viewBox={`0 0 ${W} ${H}`} className="w-full overflow-visible">
                {/* True value dashed line */}
                <line
                  x1={pad.left}
                  x2={W - pad.right}
                  y1={toY(p.true_value)}
                  y2={toY(p.true_value)}
                  stroke="#22D3EE"
                  strokeWidth="1.5"
                  strokeDasharray="6 4"
                  opacity="0.85"
                />
                <text
                  x={pad.left - 8}
                  y={toY(p.true_value) + 3.5}
                  textAnchor="end"
                  fill="#22D3EE"
                  fontSize="10"
                  fontFamily="JetBrains Mono, monospace"
                >
                  {fmtVal(p.true_value)}
                </text>

                {/* Subtle bottom baseline */}
                <line
                  x1={pad.left}
                  x2={W - pad.right}
                  y1={pad.top + plotH}
                  y2={pad.top + plotH}
                  stroke="rgba(255,255,255,0.12)"
                />

                {/* Green Adam -> L-BFGS vertical transition */}
                {lbfgsStep !== null && (
                  <g>
                    <line
                      x1={toX(lbfgsStep)}
                      x2={toX(lbfgsStep)}
                      y1={pad.top}
                      y2={pad.top + plotH}
                      stroke="#34D399"
                      strokeWidth="1.5"
                      strokeDasharray="4 3"
                    />
                    <text
                      x={toX(lbfgsStep) + 6}
                      y={pad.top + 12}
                      fill="#34D399"
                      fontSize="10"
                      fontFamily="JetBrains Mono, monospace"
                    >
                      L-BFGS
                    </text>
                  </g>
                )}

                {/* Faint future trajectory preview */}
                <path
                  d={fullGhostPath}
                  fill="none"
                  stroke="rgba(255, 107, 44, 0.16)"
                  strokeWidth="1.6"
                />

                {/* Active revealed trajectory */}
                {visiblePts.length > 1 && (
                  <path
                    d={visiblePts.join(" ")}
                    fill="none"
                    stroke="#FF6B2C"
                    strokeWidth="2.6"
                    strokeLinecap="round"
                  />
                )}

                {/* Glowing active point */}
                <circle
                  cx={toX(activeStep)}
                  cy={toY(curVal)}
                  r="4.5"
                  fill="#FFF7CC"
                  stroke="#FF6B2C"
                  strokeWidth="2"
                />

                {/* X axis step labels */}
                <text
                  x={pad.left}
                  y={H - 6}
                  fill="#71717a"
                  fontSize="10"
                  fontFamily="JetBrains Mono, monospace"
                >
                  0
                </text>
                <text
                  x={W - pad.right}
                  y={H - 6}
                  textAnchor="end"
                  fill="#71717a"
                  fontSize="10"
                  fontFamily="JetBrains Mono, monospace"
                >
                  {maxStep.toLocaleString()} adım
                </text>
              </svg>
            </div>
          );
        })}
      </div>

      <PlayScrubber
        snapshots={snapshots}
        index={idx}
        onChange={(next) => {
          setPlaying(false);
          setIdx(next);
        }}
        playing={playing}
        onTogglePlay={() => {
          if (idx >= snapshots.length - 1) setIdx(0);
          setPlaying((p) => !p);
        }}
        onReset={() => {
          setPlaying(false);
          setIdx(0);
        }}
      />

      <DeepDiveToggle>
        <p>
          <strong className="text-zinc-200">
            {t("Why Adam → L-BFGS?", "Neden Adam → L-BFGS?")}
          </strong>{" "}
          {t(
            "Adam is great for exploring the non-convex loss basin early on, but slows down in narrow valleys (typical of PDE residuals). L-BFGS approximates the inverse Hessian (second-order curvature) in float64 with strong-Wolfe line search, snapping α and q_w straight onto their true values within a few hundred steps.",
            "Adam eğitimin başında kayıp vadisini bulmakta çok iyidir ancak PDE kalıntılarının dar vadilerinde yavaşlar. L-BFGS, float64 hassasiyetinde ters Hessian (ikinci derece eğrilik) yaklaşımı ve strong-Wolfe satır aramasıyla α ve q_w'yi birkaç yüz adımda hedefe kilitler."
          )}
        </p>
      </DeepDiveToggle>
    </div>
  );
}
