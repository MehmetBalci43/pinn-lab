import { InverseParamSpec, OptimizerPhase } from "../types/experiment";

interface ParamConvergenceChartProps {
  params: InverseParamSpec[];
  steps: number[];
  phase: OptimizerPhase[];
  activeStep: number;
  activeParamValues: Record<string, number>;
}

function formatParamValue(val: number): string {
  if (Math.abs(val) > 0 && Math.abs(val) < 1e-2) {
    return val.toExponential(3);
  }
  return val.toFixed(1);
}

export function ParamConvergenceChart({
  params,
  steps,
  phase,
  activeStep,
  activeParamValues,
}: ParamConvergenceChartProps) {
  const maxStep = Math.max(1, steps[steps.length - 1] ?? 1);
  const lbfgsIdx = phase.findIndex((p) => p === "lbfgs");
  const lbfgsStep = lbfgsIdx >= 0 ? steps[lbfgsIdx] : null;

  return (
    <div className="panel-surface flex flex-col rounded-lg p-3.5">
      <div className="flex items-center justify-between">
        <h3 className="font-mono text-[11px] font-semibold tracking-[0.1em] text-[#F0F1F5] uppercase">
          Inverse Parameter Discovery
        </h3>
        <div className="flex items-center gap-3 font-mono text-[10px]">
          <span className="flex items-center gap-1 text-[#22D3EE]">
            <span className="inline-block h-0.5 w-3 border-t border-dashed border-[#22D3EE]" /> True
          </span>
          <span className="flex items-center gap-1 text-[#FF6B2C]">
            <span className="inline-block h-0.5 w-3 bg-[#FF6B2C]" /> PINN Est.
          </span>
        </div>
      </div>

      <div className="mt-2.5 grid grid-cols-1 gap-3 sm:grid-cols-2">
        {params.map((p) => {
          const allVals = [...p.history, p.true_value];
          const rawMin = Math.min(...allVals);
          const rawMax = Math.max(...allVals);
          const padSpan = Math.max((rawMax - rawMin) * 0.14, Math.abs(p.true_value) * 0.1);
          const yMin = rawMin - padSpan;
          const yMax = rawMax + padSpan;

          const W = 250;
          const H = 132;
          const pad = { top: 10, right: 10, bottom: 20, left: 46 };
          const plotW = W - pad.left - pad.right;
          const plotH = H - pad.top - pad.bottom;

          const toX = (s: number) => pad.left + (s / maxStep) * plotW;
          const toY = (v: number) =>
            pad.top + plotH * (1 - (v - yMin) / Math.max(1e-12, yMax - yMin));

          const pathD = p.history
            .map(
              (v, i) =>
                `${i === 0 ? "M" : "L"}${toX(steps[i]).toFixed(1)},${toY(v).toFixed(1)}`
            )
            .join(" ");

          const curVal = activeParamValues[p.name] ?? p.final_value;
          const curErr = Math.abs(curVal - p.true_value) / Math.abs(p.true_value) * 100;
          const errColor =
            curErr < 1.0
              ? "text-[#34D399]"
              : curErr < 5.0
                ? "text-[#FBBF24]"
                : "text-[#FB7185]";

          return (
            <div
              key={p.name}
              className="rounded-md border border-white/10 bg-[#0B0C0F] p-2.5"
            >
              <div className="flex items-baseline justify-between gap-2">
                <div className="text-xs font-medium text-[#F0F1F5]">
                  {p.label}{" "}
                  <span className="font-mono text-[10px] text-[#9499A8]">({p.unit})</span>
                </div>
                <span className={`font-mono text-[11px] font-semibold tabular-nums ${errColor}`}>
                  {curErr.toFixed(2)}% err
                </span>
              </div>

              <div className="mt-1 flex flex-wrap items-baseline gap-x-2 gap-y-0.5 font-mono text-xs tabular-nums">
                <span className="whitespace-nowrap font-bold text-[#FF6B2C]">
                  {formatParamValue(curVal)}
                </span>
                <span className="whitespace-nowrap text-[10px] text-[#9499A8]">
                  true: <span className="text-[#22D3EE]">{formatParamValue(p.true_value)}</span>
                </span>
                {p.paper_value !== null && (
                  <span className="whitespace-nowrap text-[10px] text-[#5A6070]">
                    paper: {formatParamValue(p.paper_value)}
                  </span>
                )}
              </div>

              <svg viewBox={`0 0 ${W} ${H}`} className="mt-1.5 h-[126px] w-full">
                {/* Y-axis min/true/max */}
                <line
                  x1={pad.left}
                  x2={W - pad.right}
                  y1={toY(p.true_value)}
                  y2={toY(p.true_value)}
                  stroke="#22D3EE"
                  strokeWidth="1.2"
                  strokeDasharray="4 3"
                />
                <text
                  x={pad.left - 4}
                  y={toY(p.true_value) + 3}
                  textAnchor="end"
                  fill="#22D3EE"
                  fontSize="8.5"
                  fontFamily="JetBrains Mono, monospace"
                >
                  {formatParamValue(p.true_value)}
                </text>

                {lbfgsStep !== null && (
                  <line
                    x1={toX(lbfgsStep)}
                    x2={toX(lbfgsStep)}
                    y1={pad.top}
                    y2={pad.top + plotH}
                    stroke="#34D399"
                    strokeWidth="1"
                    strokeDasharray="2 3"
                    opacity="0.65"
                  />
                )}

                <path d={pathD} fill="none" stroke="#FF6B2C" strokeWidth="1.9" />

                {/* Active epoch cursor + dot */}
                <line
                  x1={toX(activeStep)}
                  x2={toX(activeStep)}
                  y1={pad.top}
                  y2={pad.top + plotH}
                  stroke="rgba(255,255,255,0.35)"
                  strokeWidth="1"
                />
                <circle
                  cx={toX(activeStep)}
                  cy={toY(curVal)}
                  r="3.2"
                  fill="#FFF7CC"
                  stroke="#FF6B2C"
                  strokeWidth="1.5"
                />

                {/* Step labels */}
                <text
                  x={pad.left}
                  y={H - 4}
                  fill="#5A6070"
                  fontSize="8.5"
                  fontFamily="JetBrains Mono, monospace"
                >
                  0
                </text>
                <text
                  x={W - pad.right}
                  y={H - 4}
                  textAnchor="end"
                  fill="#5A6070"
                  fontSize="8.5"
                  fontFamily="JetBrains Mono, monospace"
                >
                  {maxStep.toLocaleString()}
                </text>
              </svg>
            </div>
          );
        })}
      </div>
    </div>
  );
}
