import { useMemo, useState } from "react";
import { LoadedExperiment, readFieldSlice } from "../types/experiment";

interface SliceProfileChartProps {
  experiment: LoadedExperiment;
  snapshotIndex: number;
  selectedTIdx: number;
  selectedXIdx: number;
  onChangeTIdx: (idx: number) => void;
  onChangeXIdx: (idx: number) => void;
}

export function SliceProfileChart({
  experiment,
  snapshotIndex,
  selectedTIdx,
  selectedXIdx,
  onChangeTIdx,
  onChangeXIdx,
}: SliceProfileChartProps) {
  const [sliceMode, setSliceMode] = useState<"spatial" | "temporal">("spatial");
  const { bundle, buffer, exactField } = experiment;
  const tAxis = bundle.axes[0];
  const xAxis = bundle.axes[1];
  const nt = tAxis.size;
  const nx = xAxis.size;

  const snap = bundle.binary.snapshots[snapshotIndex] ?? bundle.binary.snapshots[0];
  const predField = useMemo(
    () => readFieldSlice(buffer, snap.pred_slice),
    [buffer, snap]
  );

  // Extract 1D slice arrays + nearby noisy sensor points
  const { xs, exactVals, predVals, sensorPts, yMax, xLabel, activeSliceLabel } = useMemo(() => {
    const sensorX = bundle.sensors.coords["x"] ?? [];
    const sensorT = bundle.sensors.coords["t"] ?? [];
    const sensorObs = bundle.sensors.observed;

    if (sliceMode === "spatial") {
      const tVal = tAxis.values[selectedTIdx];
      const eArr = Array.from({ length: nx }, (_, xi) => exactField[selectedTIdx * nx + xi]);
      const pArr = Array.from({ length: nx }, (_, xi) => predField[selectedTIdx * nx + xi]);
      const tTol = (tAxis.max - tAxis.min) * 0.045;
      const pts: { x: number; y: number }[] = [];
      for (let i = 0; i < sensorX.length; i++) {
        if (Math.abs(sensorT[i] - tVal) <= tTol) {
          pts.push({ x: sensorX[i], y: sensorObs[i] });
        }
      }
      const peak = Math.max(5, ...eArr, ...pArr, ...pts.map((p) => p.y)) * 1.1;
      return {
        xs: xAxis.values,
        exactVals: eArr,
        predVals: pArr,
        sensorPts: pts,
        yMax: peak,
        xLabel: `${xAxis.label} (${xAxis.unit})`,
        activeSliceLabel: `t = ${tVal.toFixed(0)} s`,
      };
    }

    // Temporal slice at fixed x
    const xVal = xAxis.values[selectedXIdx];
    const eArr = Array.from({ length: nt }, (_, ti) => exactField[ti * nx + selectedXIdx]);
    const pArr = Array.from({ length: nt }, (_, ti) => predField[ti * nx + selectedXIdx]);
    const xTol = (xAxis.max - xAxis.min) * 0.045;
    const pts: { x: number; y: number }[] = [];
    for (let i = 0; i < sensorX.length; i++) {
      if (Math.abs(sensorX[i] - xVal) <= xTol) {
        pts.push({ x: sensorT[i], y: sensorObs[i] });
      }
    }
    const peak = Math.max(5, ...eArr, ...pArr, ...pts.map((p) => p.y)) * 1.1;
    return {
      xs: tAxis.values,
      exactVals: eArr,
      predVals: pArr,
      sensorPts: pts,
      yMax: peak,
      xLabel: `${tAxis.label} (${tAxis.unit})`,
      activeSliceLabel: `x = ${xVal.toFixed(2)} m`,
    };
  }, [sliceMode, selectedTIdx, selectedXIdx, exactField, predField, xAxis, tAxis, nx, nt, bundle.sensors]);

  // SVG layout dimensions
  const W = 520;
  const H = 220;
  const pad = { top: 14, right: 16, bottom: 32, left: 42 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  const xMin = xs[0];
  const xMax = xs[xs.length - 1];
  const toX = (v: number) => pad.left + ((v - xMin) / Math.max(1e-6, xMax - xMin)) * plotW;
  const toY = (v: number) => pad.top + plotH - (Math.max(-2, v) / Math.max(1e-6, yMax)) * plotH;

  const makePath = (vals: number[]) =>
    vals.map((v, i) => `${i === 0 ? "M" : "L"}${toX(xs[i]).toFixed(1)},${toY(v).toFixed(1)}`).join(" ");

  const quickPresets =
    sliceMode === "spatial"
      ? [
          { label: "900s", idx: Math.round(0.25 * (nt - 1)) },
          { label: "2100s", idx: Math.round((2100 / tAxis.max) * (nt - 1)) },
          { label: "3300s", idx: Math.round((3300 / tAxis.max) * (nt - 1)) },
        ]
      : [
          { label: "0.3m", idx: Math.round(0.3 * (nx - 1)) },
          { label: "0.6m", idx: Math.round(0.6 * (nx - 1)) },
          { label: "0.9m", idx: Math.round(0.9 * (nx - 1)) },
        ];

  return (
    <div className="panel-surface flex flex-col rounded-lg p-3.5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h3 className="font-mono text-[11px] font-semibold tracking-[0.1em] text-[#F0F1F5] uppercase">
            1D Slice: Exact vs. Predicted ({activeSliceLabel})
          </h3>
          <div className="mt-0.5 flex items-center gap-3 font-mono text-[10px]">
            <span className="flex items-center gap-1 text-[#22D3EE]">
              <span className="inline-block h-0.5 w-3 border-t border-dashed border-[#22D3EE]" /> Exact
            </span>
            <span className="flex items-center gap-1 text-[#FF6B2C]">
              <span className="inline-block h-0.5 w-3 bg-[#FF6B2C]" /> PINN
            </span>
            {sensorPts.length > 0 && (
              <span className="flex items-center gap-1 text-[#22D3EE]/70">
                ▲ Sensors ({bundle.sensors.noise_level_pct}% noise)
              </span>
            )}
          </div>
        </div>

        <div className="flex items-center gap-1.5">
          <div className="flex rounded-md border border-white/10 bg-[#050507] p-0.5 font-mono text-[10px]">
            <button
              onClick={() => setSliceMode("spatial")}
              className={`rounded px-2 py-1 transition ${
                sliceMode === "spatial"
                  ? "bg-white/15 font-semibold text-[#F0F1F5]"
                  : "text-[#9499A8] hover:text-[#F0F1F5]"
              }`}
            >
              T(x)
            </button>
            <button
              onClick={() => setSliceMode("temporal")}
              className={`rounded px-2 py-1 transition ${
                sliceMode === "temporal"
                  ? "bg-white/15 font-semibold text-[#F0F1F5]"
                  : "text-[#9499A8] hover:text-[#F0F1F5]"
              }`}
            >
              T(t)
            </button>
          </div>
          <div className="flex gap-1 font-mono text-[10px]">
            {quickPresets.map((p) => (
              <button
                key={p.label}
                onClick={() =>
                  sliceMode === "spatial" ? onChangeTIdx(p.idx) : onChangeXIdx(p.idx)
                }
                className="rounded border border-white/10 px-1.5 py-1 text-[#9499A8] transition hover:border-white/25 hover:text-[#F0F1F5]"
              >
                {p.label}
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* Responsive SVG Plot */}
      <svg viewBox={`0 0 ${W} ${H}`} className="mt-2 h-[220px] w-full">
        {/* Horizontal gridlines */}
        {[0, 0.25, 0.5, 0.75, 1].map((f) => {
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
                x={pad.left - 6}
                y={y + 3}
                textAnchor="end"
                fill="#5A6070"
                fontSize="9.5"
                fontFamily="JetBrains Mono, monospace"
              >
                {v.toFixed(0)}°
              </text>
            </g>
          );
        })}

        {/* Vertical axis ticks */}
        {[0, 0.5, 1].map((f) => {
          const x = pad.left + plotW * f;
          const v = xMin + (xMax - xMin) * f;
          return (
            <text
              key={f}
              x={x}
              y={H - 12}
              textAnchor="middle"
              fill="#9499A8"
              fontSize="9.5"
              fontFamily="JetBrains Mono, monospace"
            >
              {sliceMode === "spatial" ? `${v.toFixed(1)}m` : `${v.toFixed(0)}s`}
            </text>
          );
        })}

        {/* Sensor observation markers */}
        {sensorPts.map((pt, i) => {
          const cx = toX(pt.x);
          const cy = toY(pt.y);
          return (
            <polygon
              key={i}
              points={`${cx},${cy - 3.5} ${cx - 3.2},${cy + 2.5} ${cx + 3.2},${cy + 2.5}`}
              fill="rgba(34, 211, 238, 0.55)"
            />
          );
        })}

        {/* Exact reference curve */}
        <path
          d={makePath(exactVals)}
          fill="none"
          stroke="#22D3EE"
          strokeWidth="1.8"
          strokeDasharray="5 3"
        />

        {/* PINN predicted curve */}
        <path
          d={makePath(predVals)}
          fill="none"
          stroke="#FF6B2C"
          strokeWidth="2.2"
        />

        {/* X Axis Label */}
        <text
          x={pad.left + plotW / 2}
          y={H - 1}
          textAnchor="middle"
          fill="#5A6070"
          fontSize="9.5"
          fontFamily="JetBrains Mono, monospace"
        >
          {xLabel}
        </text>
      </svg>
    </div>
  );
}
