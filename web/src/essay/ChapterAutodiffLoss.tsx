import { useMemo, useState } from "react";
import { MathBlock } from "../core/components/MathBlock";
import { LoadedExperiment, readFieldSlice } from "../core/types/experiment";
import { CodeToggle } from "./CodeToggle";

interface ChapterAutodiffLossProps {
  experiment: LoadedExperiment;
}

const AUTODIFF_CODE = `# 1) İç noktalarda Otomatik Türev (create_graph=True kritik!)
T_col = self.net(torch.cat([x_col, t_col], dim=1))
dT_dt = torch.autograd.grad(T_col, t_col, grad_outputs=ones, create_graph=True)[0]
dT_dx = torch.autograd.grad(T_col, x_col, grad_outputs=ones, create_graph=True)[0]
d2T_dx2 = torch.autograd.grad(dT_dx, x_col, grad_outputs=ones, create_graph=True)[0]

# 2) Fizik Kalıntısı (Residual): Sol taraf ile sağ taraf eşit olmalı!
f_pde = dT_dt - self.p_alpha * d2T_dx2
loss_pde = torch.mean(f_pde ** 2)

# 3) Ağırlıklı Toplam Kayıp & Geri Yayılım (θ, α, q_w birlikte güncellenir)
total_loss = 10.0 * loss_data + 10.0 * loss_pde + 1.0 * loss_lbc
total_loss.backward()`;

/**
 * Bölüm 04: Canlı Fizik Dedektörü (AutoDiff → PDE Residual → Backprop)
 * Users drag a probe coordinate `x` along the wall and compare Early (Step ~100) vs.
 * Converged (Step 2800) to see REAL ∂T̂/∂t vs. α·∂²T̂/∂x² numbers and the live penalty!
 */
export function ChapterAutodiffLoss({ experiment }: ChapterAutodiffLossProps) {
  const { bundle, buffer } = experiment;
  const tAxis = bundle.axes[0];
  const xAxis = bundle.axes[1];
  const nt = tAxis.size;
  const nx = xAxis.size;

  const [probeMode, setProbeMode] = useState<"early" | "converged">("early");
  const [xIdx, setXIdx] = useState<number>(2); // x = 0.04 m where early PDE mismatch is vivid

  // Pick early (~Step 100) and final snapshot indices
  const { earlyIdx, finalIdx } = useMemo(() => {
    const snaps = bundle.binary.snapshots;
    let best = 1;
    let bestDiff = Infinity;
    for (let i = 0; i < snaps.length; i++) {
      const d = Math.abs(snaps[i].step - 100);
      if (d < bestDiff) {
        bestDiff = d;
        best = i;
      }
    }
    return { earlyIdx: best, finalIdx: snaps.length - 1 };
  }, [bundle.binary.snapshots]);

  const snapIdx = probeMode === "early" ? earlyIdx : finalIdx;
  const snap = bundle.binary.snapshots[snapIdx];
  const field = useMemo(() => readFieldSlice(buffer, snap.pred_slice), [buffer, snap]);

  // Evaluate REAL central finite-difference derivatives on the PINN predicted field at t = 2100s
  const tIdx = Math.round((2100 / tAxis.max) * (nt - 1));
  const safeXIdx = Math.min(nx - 2, Math.max(1, xIdx));
  const safeTIdx = Math.min(nt - 2, Math.max(1, tIdx));

  const dx = xAxis.values[1] - xAxis.values[0];
  const dt = tAxis.values[1] - tAxis.values[0];
  const alphaEst = snap.params["alpha"] ?? 9.868e-5;

  const T_center = field[safeTIdx * nx + safeXIdx];
  const dT_dt =
    (field[(safeTIdx + 1) * nx + safeXIdx] - field[(safeTIdx - 1) * nx + safeXIdx]) /
    (2 * dt);
  const d2T_dx2 =
    (field[safeTIdx * nx + (safeXIdx + 1)] -
      2 * T_center +
      field[safeTIdx * nx + (safeXIdx - 1)]) /
    (dx * dx);

  const lhs = dT_dt;                   // °C/s
  const rhs = alphaEst * d2T_dx2;      // °C/s
  const residual = Math.abs(lhs - rhs); // °C/s
  const residualPct = Math.min(100, (residual / 0.008) * 100);
  const isBalanced = residual < 0.0006;

  // Mini wall curve for interactive probe dragging
  const profile = useMemo(
    () => Array.from({ length: nx }, (_, xi) => field[safeTIdx * nx + xi]),
    [field, safeTIdx, nx]
  );
  const yMax = Math.max(25, ...profile) * 1.12;

  const W = 760;
  const H = 148;
  const pad = { top: 14, right: 20, bottom: 26, left: 46 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;
  const toX = (i: number) => pad.left + (i / (nx - 1)) * plotW;
  const toY = (v: number) => pad.top + plotH * (1 - Math.max(0, v) / yMax);

  const curvePath = profile
    .map((v, i) => `${i === 0 ? "M" : "L"}${toX(i).toFixed(1)},${toY(v).toFixed(1)}`)
    .join(" ");

  return (
    <div className="flex flex-col">
      <div className="mb-5 flex flex-wrap items-end justify-between gap-4">
        <div className="max-w-2xl">
          <div className="font-mono text-xs tracking-[0.16em] text-[#FF6B2C] uppercase">
            Bölüm 04
          </div>
          <h1 className="mt-2 text-2xl font-semibold tracking-tight text-zinc-100 sm:text-3xl">
            Canlı Fizik Dedektörü: AutoDiff & Ceza
          </h1>
          <p className="mt-2.5 text-base leading-relaxed text-zinc-400">
            Ağın çıktısı <MathBlock latex="\hat{T}" /> her noktada ısı denklemine sokulur.
            Aşağıdaki <span className="text-[#22D3EE]">probu</span> duvar boyunca kaydır:
            denklemin iki tarafı tutmuyorsa aradaki fark ceza olarak geri akar.
          </p>
        </div>

        {/* Early vs Converged Toggle */}
        <div className="flex items-center gap-1 rounded-full border border-white/10 bg-white/[0.03] p-1 font-mono text-xs">
          <button
            onClick={() => setProbeMode("early")}
            className={`rounded-full px-3.5 py-1.5 transition ${
              probeMode === "early"
                ? "bg-rose-500/15 font-semibold text-rose-400 ring-1 ring-rose-500/50"
                : "text-zinc-400 hover:text-zinc-200"
            }`}
          >
            Eğitim Başı (Adım {bundle.binary.snapshots[earlyIdx].step})
          </button>
          <button
            onClick={() => setProbeMode("converged")}
            className={`rounded-full px-3.5 py-1.5 transition ${
              probeMode === "converged"
                ? "bg-[#34D399]/15 font-semibold text-[#34D399] ring-1 ring-[#34D399]/50"
                : "text-zinc-400 hover:text-zinc-200"
            }`}
          >
            Eğitim Sonu (Adım {bundle.binary.snapshots[finalIdx].step})
          </button>
        </div>
      </div>

      {/* Interactive Probe Curve */}
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full overflow-visible">
        <line x1={pad.left} x2={W - pad.right} y1={pad.top + plotH} y2={pad.top + plotH} stroke="rgba(255,255,255,0.12)" />
        <path d={curvePath} fill="none" stroke="#FF6B2C" strokeWidth="2.4" />
        {/* Probe vertical line + glowing cyan node */}
        <line
          x1={toX(safeXIdx)}
          x2={toX(safeXIdx)}
          y1={pad.top}
          y2={pad.top + plotH}
          stroke="#22D3EE"
          strokeWidth="1.4"
          strokeDasharray="4 3"
        />
        <circle
          cx={toX(safeXIdx)}
          cy={toY(T_center)}
          r="6"
          fill="#22D3EE"
          stroke="#09090b"
          strokeWidth="2"
        />
        <text
          x={toX(safeXIdx)}
          y={pad.top - 2}
          textAnchor="middle"
          fill="#22D3EE"
          fontSize="11"
          fontFamily="JetBrains Mono, monospace"
        >
          x = {xAxis.values[safeXIdx].toFixed(2)} m · T̂ = {T_center.toFixed(1)}°C
        </text>
        <text x={pad.left} y={H - 6} fill="#71717a" fontSize="10" fontFamily="JetBrains Mono, monospace">
          0.0 m
        </text>
        <text x={W - pad.right} y={H - 6} textAnchor="end" fill="#71717a" fontSize="10" fontFamily="JetBrains Mono, monospace">
          1.0 m (t = 2100 s)
        </text>
      </svg>

      {/* Probe Position Slider */}
      <div className="mt-1 flex items-center gap-4">
        <span className="font-mono text-xs text-zinc-500">Probu kaydır:</span>
        <input
          type="range"
          className="essay-slider flex-1"
          min={1}
          max={nx - 2}
          step={1}
          value={safeXIdx}
          onChange={(e) => setXIdx(Number(e.target.value))}
          aria-label="Duvar üzerindeki prob konumu"
        />
      </div>

      {/* Live Equation Balance Readout (LHS vs RHS -> Penalty) */}
      <div className="mt-6 grid grid-cols-1 gap-4 border-t border-white/[0.08] pt-5 sm:grid-cols-3">
        <div>
          <div className="font-mono text-[11px] text-zinc-500">
            Sol Taraf · <MathBlock latex={String.raw`\partial \hat{T} / \partial t`} />
          </div>
          <div className="mt-1 font-mono text-xl font-bold tabular-nums text-[#22D3EE]">
            {(lhs * 1000).toFixed(3)}{" "}
            <span className="text-xs font-normal text-zinc-500">m°C/s</span>
          </div>
          <div className="mt-0.5 text-[11px] text-zinc-500">Isınma hızı (AutoDiff)</div>
        </div>

        <div>
          <div className="font-mono text-[11px] text-zinc-500">
            Sağ Taraf · <MathBlock latex={String.raw`\alpha\,\partial^2 \hat{T} / \partial x^2`} />
          </div>
          <div className="mt-1 font-mono text-xl font-bold tabular-nums text-[#FF6B2C]">
            {(rhs * 1000).toFixed(3)}{" "}
            <span className="text-xs font-normal text-zinc-500">m°C/s</span>
          </div>
          <div className="mt-0.5 text-[11px] text-zinc-500">Eğrilik × α (AutoDiff)</div>
        </div>

        <div>
          <div className="font-mono text-[11px] text-zinc-500">
            Fizik Cezası · <MathBlock latex={String.raw`|f_{\text{PDE}}|` } />
          </div>
          <div
            className={`mt-1 font-mono text-xl font-bold tabular-nums ${
              isBalanced ? "text-[#34D399]" : "text-rose-400"
            }`}
          >
            {(residual * 1000).toFixed(3)}{" "}
            <span className="text-xs font-normal text-zinc-500">m°C/s</span>
          </div>
          <div className="mt-1.5 h-1.5 w-full overflow-hidden rounded-full bg-white/10">
            <div
              className={`h-full rounded-full transition-all duration-200 ${
                isBalanced ? "bg-[#34D399]" : "bg-rose-500"
              }`}
              style={{ width: `${Math.max(4, residualPct)}%` }}
            />
          </div>
          <div className="mt-1 text-[11px] text-zinc-500">
            {isBalanced
              ? "Fizik sağlandı → gradyan durulur"
              : "Uyumsuzluk var → ∂L/∂θ, ∂L/∂α geri akar"}
          </div>
        </div>
      </div>

      <CodeToggle
        title="PyTorch AutoDiff & Geri Yayılım Kodunu Gör"
        filename="engine/pinn_lab/modules/m01_heat_1d/model.py"
        code={AUTODIFF_CODE}
      />
    </div>
  );
}
