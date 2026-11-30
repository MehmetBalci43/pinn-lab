import { useMemo } from "react";
import { useLang } from "../core/i18n";
import { LoadedExperiment, readFieldSlice } from "../core/types/experiment";

interface EssayPlot1DProps {
  experiment: LoadedExperiment;
  snapshotIndex: number;
  timeSeconds?: number;
  showSensorZone?: boolean;
  caption?: string;
}

/**
 * Clean, frameless 3Blue1Brown-style 1D spatial temperature plot T(x).
 * Displays dashed cyan Exact curve, glowing molten-orange PINN curve,
 * and translucent cyan noisy sensor triangles directly on #09090b.
 */
export function EssayPlot1D({
  experiment,
  snapshotIndex,
  timeSeconds = 2100,
  showSensorZone = false,
  caption,
}: EssayPlot1DProps) {
  const { t } = useLang();
  const { bundle, buffer, exactField } = experiment;
  const tAxis = bundle.axes[0];
  const xAxis = bundle.axes[1];
  const nx = xAxis.size;
  const nt = tAxis.size;

  const tIdx = useMemo(() => {
    const frac = Math.min(1, Math.max(0, timeSeconds / Math.max(1, tAxis.max)));
    return Math.round(frac * (nt - 1));
  }, [timeSeconds, tAxis.max, nt]);

  const snap =
    bundle.binary.snapshots[
      Math.min(Math.max(0, snapshotIndex), bundle.binary.snapshots.length - 1)
    ];

  const predField = useMemo(
    () => readFieldSlice(buffer, snap.pred_slice),
    [buffer, snap]
  );

  const { exactVals, predVals, sensorPts, yMax, tActual } = useMemo(() => {
    const tVal = tAxis.values[tIdx];
    const eArr = Array.from({ length: nx }, (_, xi) => exactField[tIdx * nx + xi]);
    const pArr = Array.from({ length: nx }, (_, xi) => predField[tIdx * nx + xi]);

    const sx = bundle.sensors.coords["x"] ?? [];
    const st = bundle.sensors.coords["t"] ?? [];
    const sObs = bundle.sensors.observed;
    const tTol = (tAxis.max - tAxis.min) * 0.05;
    const pts: { x: number; y: number }[] = [];
    for (let i = 0; i < sx.length; i++) {
      if (Math.abs(st[i] - tVal) <= tTol) {
        pts.push({ x: sx[i], y: sObs[i] });
      }
    }

    const peak = Math.max(24, ...eArr, ...pArr, ...pts.map((p) => p.y)) * 1.12;
    return { exactVals: eArr, predVals: pArr, sensorPts: pts, yMax: peak, tActual: tVal };
  }, [tIdx, nx, exactField, predField, bundle.sensors, tAxis]);

  const W = 760;
  const H = 310;
  const pad = { top: 22, right: 24, bottom: 38, left: 48 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  const toX = (x: number) =>
    pad.left + ((x - xAxis.min) / Math.max(1e-6, xAxis.max - xAxis.min)) * plotW;
  const toY = (y: number) =>
    pad.top + plotH - (Math.min(yMax, Math.max(-2, y)) / Math.max(1e-6, yMax)) * plotH;

  const makePath = (vals: number[]) =>
    vals
      .map((v, i) => `${i === 0 ? "M" : "L"}${toX(xAxis.values[i]).toFixed(1)},${toY(v).toFixed(1)}`)
      .join(" ");

  const [sMin, sMax] = bundle.sensors.spatial_range;

  return (
    <div className="w-full">
      {/* Minimal floating legend */}
      <div className="mb-2 flex flex-wrap items-center justify-between gap-2 font-mono text-xs text-zinc-400">
        <div className="flex items-center gap-5">
          <span className="flex items-center gap-2 text-[#22D3EE]">
            <span className="inline-block h-0.5 w-4 border-t-2 border-dashed border-[#22D3EE]" />
            {t("Exact Temperature", "Gerçek Sıcaklık")}
          </span>
          <span className="flex items-center gap-2 text-[#FF6B2C]">
            <span className="inline-block h-0.5 w-4 bg-[#FF6B2C]" />
            {t("PINN Prediction", "PINN Tahmini")}
          </span>
          {sensorPts.length > 0 && (
            <span className="flex items-center gap-1.5 text-[#22D3EE]/75">
              ▲ {t("Sensors", "Sensör")} ({bundle.sensors.noise_level_pct}% {t("noise", "gürültü")})
            </span>
          )}
        </div>
        <span className="tabular-nums text-zinc-500">
          {caption ?? `t = ${tActual.toFixed(0)} s · ${t("Step", "Adım")} ${snap.step.toLocaleString()}`}
        </span>
      </div>

      <svg viewBox={`0 0 ${W} ${H}`} className="w-full overflow-visible">
        <defs>
          <filter id="pinn-glow" x="-15%" y="-15%" width="130%" height="130%">
            <feGaussianBlur stdDeviation="3.5" result="blur" />
            <feMerge>
              <feMergeNode in="blur" />
              <feMergeNode in="SourceGraphic" />
            </feMerge>
          </filter>
        </defs>

        {/* Optional highlighted sensor zone (e.g. stress test) */}
        {showSensorZone && (
          <g>
            <rect
              x={toX(sMin)}
              y={pad.top}
              width={Math.max(2, toX(sMax) - toX(sMin))}
              height={plotH}
              fill="rgba(34, 211, 238, 0.06)"
              stroke="rgba(34, 211, 238, 0.28)"
              strokeDasharray="4 4"
            />
            <text
              x={(toX(sMin) + toX(sMax)) / 2}
              y={pad.top + 16}
              textAnchor="middle"
              fill="rgba(34, 211, 238, 0.8)"
              fontSize="10.5"
              fontFamily="JetBrains Mono, monospace"
            >
              {t("Sensor Zone", "Sensör Bölgesi")} [{sMin.toFixed(1)}m – {sMax.toFixed(1)}m]
            </text>
          </g>
        )}

        {/* Subtle horizontal gridlines */}
        {[0, 0.33, 0.66, 1].map((f) => {
          const y = pad.top + plotH * (1 - f);
          const v = f * yMax;
          return (
            <g key={f}>
              <line
                x1={pad.left}
                x2={W - pad.right}
                y1={y}
                y2={y}
                stroke="rgba(255,255,255,0.06)"
              />
              <text
                x={pad.left - 10}
                y={y + 3.5}
                textAnchor="end"
                fill="#71717a"
                fontSize="10.5"
                fontFamily="JetBrains Mono, monospace"
              >
                {v.toFixed(0)}°C
              </text>
            </g>
          );
        })}

        {/* Baseline axis */}
        <line
          x1={pad.left}
          x2={W - pad.right}
          y1={pad.top + plotH}
          y2={pad.top + plotH}
          stroke="rgba(255,255,255,0.16)"
        />

        {/* X axis ticks */}
        {[0, 0.25, 0.5, 0.75, 1].map((xVal) => (
          <text
            key={xVal}
            x={toX(xVal)}
            y={H - 12}
            textAnchor="middle"
            fill="#71717a"
            fontSize="10.5"
            fontFamily="JetBrains Mono, monospace"
          >
            {xVal.toFixed(2)} m
          </text>
        ))}

        {/* Noisy sensor triangles */}
        {sensorPts.map((pt, i) => {
          const cx = toX(pt.x);
          const cy = toY(pt.y);
          return (
            <polygon
              key={i}
              points={`${cx},${cy - 4.5} ${cx - 4},${cy + 3.2} ${cx + 4},${cy + 3.2}`}
              fill="rgba(34, 211, 238, 0.62)"
            />
          );
        })}

        {/* Exact reference curve */}
        <path
          d={makePath(exactVals)}
          fill="none"
          stroke="#22D3EE"
          strokeWidth="2.1"
          strokeDasharray="7 5"
          opacity="0.9"
        />

        {/* PINN prediction curve with subtle glow */}
        <path
          d={makePath(predVals)}
          fill="none"
          stroke="#FF6B2C"
          strokeWidth="2.8"
          strokeLinecap="round"
          filter="url(#pinn-glow)"
        />
      </svg>
    </div>
  );
}
