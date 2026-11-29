import { useMemo } from "react";
import { LossHistory } from "../types/experiment";

interface LossChartProps {
  history: LossHistory;
  activeStep: number;
}

const COMP_COLORS: Record<string, string> = {
  total: "#F0F1F5",
  data: "#22D3EE",
  pde: "#FF6B2C",
  lbc: "#E11D48",
  rbc: "#FBBF24",
  ic: "#A78BFA",
};

export function LossChart({ history, activeStep }: LossChartProps) {
  const { steps, phase, total, components } = history;

  const { minLog, maxLog, maxStep, lbfgsStep, seriesKeys } = useMemo(() => {
    const keys = ["total", ...Object.keys(components)];
    const allVals: number[] = [];
    total.forEach((v) => v > 0 && allVals.push(Math.log10(v)));
    Object.values(components).forEach((arr) =>
      arr.forEach((v) => v > 0 && allVals.push(Math.log10(v)))
    );

    const minL = Math.floor(Math.min(...allVals, -5));
    const maxL = Math.ceil(Math.max(...allVals, 1));
    const lbfgsIdx = phase.findIndex((p) => p === "lbfgs");
    return {
      minLog: minL,
      maxLog: maxL,
      maxStep: Math.max(1, steps[steps.length - 1] ?? 1),
      lbfgsStep: lbfgsIdx >= 0 ? steps[lbfgsIdx] : null,
      seriesKeys: keys,
    };
  }, [steps, phase, total, components]);

  const W = 520;
  const H = 200;
  const pad = { top: 14, right: 16, bottom: 26, left: 46 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  const toX = (s: number) => pad.left + (s / maxStep) * plotW;
  const toY = (v: number) => {
    const lv = Math.log10(Math.max(1e-12, v));
    const clamped = Math.min(maxLog, Math.max(minLog, lv));
    return pad.top + plotH * (1 - (clamped - minLog) / Math.max(1e-6, maxLog - minLog));
  };

  const makePath = (vals: number[]) =>
    vals
      .map((v, i) => `${i === 0 ? "M" : "L"}${toX(steps[i]).toFixed(1)},${toY(v).toFixed(1)}`)
      .join(" ");

  const yTicks: number[] = [];
  const tickStep = Math.max(1, Math.ceil((maxLog - minLog) / 4));
  for (let e = minLog; e <= maxLog; e += tickStep) yTicks.push(e);

  return (
    <div className="panel-surface flex flex-col rounded-lg p-3.5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 className="font-mono text-[11px] font-semibold tracking-[0.1em] text-[#F0F1F5] uppercase">
          Loss Convergence (Log₁₀ Scale)
        </h3>
        <div className="flex flex-wrap items-center gap-2.5 font-mono text-[10px]">
          {seriesKeys.map((k) => (
            <span key={k} className="flex items-center gap-1 text-[#9499A8] uppercase">
              <span
                className="inline-block h-1.5 w-1.5 rounded-full"
                style={{ backgroundColor: COMP_COLORS[k] ?? "#9499A8" }}
              />
              {k}
            </span>
          ))}
        </div>
      </div>

      <svg viewBox={`0 0 ${W} ${H}`} className="mt-2 h-[196px] w-full">
        {/* Horizontal log ticks */}
        {yTicks.map((exp) => {
          const y = toY(Math.pow(10, exp));
          return (
            <g key={exp}>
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
                fontSize="9"
                fontFamily="JetBrains Mono, monospace"
              >
                10^{exp}
              </text>
            </g>
          );
        })}

        {/* Adam -> L-BFGS transition line */}
        {lbfgsStep !== null && (
          <g>
            <line
              x1={toX(lbfgsStep)}
              x2={toX(lbfgsStep)}
              y1={pad.top}
              y2={pad.top + plotH}
              stroke="#34D399"
              strokeWidth="1"
              strokeDasharray="3 3"
              opacity="0.7"
            />
            <text
              x={toX(lbfgsStep) + 4}
              y={pad.top + 10}
              fill="#34D399"
              fontSize="8.5"
              fontFamily="JetBrains Mono, monospace"
            >
              L-BFGS
            </text>
          </g>
        )}

        {/* Component loss paths */}
        {Object.entries(components).map(([key, vals]) => (
          <path
            key={key}
            d={makePath(vals)}
            fill="none"
            stroke={COMP_COLORS[key] ?? "#9499A8"}
            strokeWidth="1.35"
            opacity="0.82"
          />
        ))}

        {/* Total loss path */}
        <path
          d={makePath(total)}
          fill="none"
          stroke={COMP_COLORS.total}
          strokeWidth="2"
        />

        {/* Active Epoch Cursor */}
        <line
          x1={toX(activeStep)}
          x2={toX(activeStep)}
          y1={pad.top}
          y2={pad.top + plotH}
          stroke="#FF6B2C"
          strokeWidth="1.2"
          opacity="0.85"
        />

        {/* X axis ticks */}
        {[0, 0.5, 1].map((f) => {
          const s = Math.round(f * maxStep);
          return (
            <text
              key={f}
              x={toX(s)}
              y={H - 7}
              textAnchor="middle"
              fill="#9499A8"
              fontSize="9"
              fontFamily="JetBrains Mono, monospace"
            >
              {s.toLocaleString()}
            </text>
          );
        })}
      </svg>
    </div>
  );
}
