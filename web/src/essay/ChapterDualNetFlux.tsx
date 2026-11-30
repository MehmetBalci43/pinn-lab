import { useEffect, useState } from "react";
import { Pause, Play, RotateCcw } from "lucide-react";
import { MathBlock } from "../core/components/MathBlock";
import { useLang } from "../core/i18n";
import { CodeToggle } from "./CodeToggle";
import { DeepDiveToggle } from "./DeepDiveToggle";

export interface DualNetData {
  title: string;
  wall_sec: number;
  alpha_true: number;
  alpha_pred: number;
  alpha_error_pct: number;
  q_l2_error_pct: number;
  field_l2_error_pct: number;
  noise_pct: number;
  t_values: number[];
  q_true: number[];
  weight_history: { steps: number[]; w_pde: number[]; w_lbc: number[] };
  snapshots: {
    step: number;
    phase: "adam" | "lbfgs";
    elapsed_sec: number;
    loss: number;
    alpha: number;
    q_l2_error_pct: number;
    q_pred: number[];
  }[];
}

export type DualNetBundle = DualNetData;

interface ChapterDualNetFluxProps {
  data: DualNetData;
  isActive: boolean;
}

const DUAL_NET_CODE = `# Coupled Dual-Network: T_theta(x,t) + unknown boundary flux network q_phi(t)
net_T = MLP([2, 24, 24, 24, 24, 1], activation="tanh")
net_q = MLP([1, 24, 24, 1], activation="tanh")

# Left Neumann BC driven continuously by the second network q_phi(t)
q_hat_pred = net_q(t_bc)
loss_lbc = torch.mean((dT_dx_lbc + q_hat_pred) ** 2)

# Boundary-clustered collocation (x = u^1.6) + balanced weights (25, 5, 5)
total_loss = 25.0 * loss_data + 5.0 * loss_pde + 5.0 * loss_lbc + loss_rbc + loss_ic`;

/**
 * Chapter 10: Time-Varying Boundary Flux q_w(t) (Dual-Network PINN)
 */
export function ChapterDualNetFlux({ data, isActive }: ChapterDualNetFluxProps) {
  const { t } = useLang();
  const snaps = data.snapshots;
  const [idx, setIdx] = useState(snaps.length - 1);
  const [playing, setPlaying] = useState(false);

  useEffect(() => {
    if (!playing || !isActive) return;
    const maxIdx = snaps.length - 1;
    const id = window.setInterval(() => {
      setIdx((prev) => {
        if (prev >= maxIdx) {
          setPlaying(false);
          return maxIdx;
        }
        return prev + 1;
      });
    }, 120);
    return () => window.clearInterval(id);
  }, [playing, isActive, snaps.length]);

  const snap = snaps[idx] ?? snaps[0];
  const ts = data.t_values;
  const tMax = ts[ts.length - 1] || 1600;
  const yMin = 0;
  const yMax = 28000;

  const W = 760;
  const H = 260;
  const pad = { top: 20, right: 20, bottom: 34, left: 56 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  const toX = (tv: number) => pad.left + (tv / tMax) * plotW;
  const toY = (q: number) =>
    pad.top + plotH * (1 - (Math.min(yMax, Math.max(yMin, q)) - yMin) / (yMax - yMin));

  const makePath = (vals: number[]) =>
    vals.map((v, i) => `${i === 0 ? "M" : "L"}${toX(ts[i]).toFixed(1)},${toY(v).toFixed(1)}`).join(" ");

  const alphaErr = (Math.abs(snap.alpha - data.alpha_true) / data.alpha_true) * 100;

  return (
    <div className="flex flex-col">
      <div className="mb-6 max-w-3xl">
        <div className="font-mono text-xs tracking-[0.16em] text-[#FF6B2C] uppercase">
          {t("Chapter 10", "Bölüm 10")}
        </div>
        <h1 className="mt-2 text-2xl font-semibold tracking-tight text-zinc-100 sm:text-3xl">
          {t("Time-Varying Boundary Flux", "Zamana Bağlı Sınır Akısı")}{" "}
          <MathBlock latex="q_w(t)" />
        </h1>
        <p className="mt-2.5 text-base leading-relaxed text-zinc-400">
          {t(
            "When the left-wall flux oscillates in time rather than staying constant, a second neural network q_φ(t) learns the unknown boundary function alongside T_θ(x, t) and α in a single coupled training run.",
            "Sol duvardaki ısı akısı sabit kalmayıp zamanla değiştiğinde, ikinci bir sinir ağı q_φ(t) bilinmeyen sınır fonksiyonunu T_θ(x, t) ve α ile aynı eğitimde birlikte öğrenir."
          )}
        </p>
      </div>

      {/* Legend & Live Metrics */}
      <div className="mb-2 flex flex-wrap items-center justify-between gap-2 font-mono text-xs text-zinc-400">
        <div className="flex items-center gap-5">
          <span className="flex items-center gap-2 text-[#22D3EE]">
            <span className="inline-block h-0.5 w-4 border-t-2 border-dashed border-[#22D3EE]" />
            {t("Exact Sinusoidal Flux q_w(t)", "Gerçek Sinüs Akısı q_w(t)")}
          </span>
          <span className="flex items-center gap-2 text-[#FF6B2C]">
            <span className="inline-block h-0.5 w-4 bg-[#FF6B2C]" />
            {t("2nd Network q_φ(t)", "2. Ağ Tahmini q_φ(t)")}
          </span>
        </div>
        <div className="flex items-center gap-3 tabular-nums">
          <span>
            q(t) L₂:{" "}
            <strong
              className={
                snap.q_l2_error_pct < 5
                  ? "text-[#34D399]"
                  : snap.q_l2_error_pct < 12
                    ? "text-amber-400"
                    : "text-rose-400"
              }
            >
              {t(`${snap.q_l2_error_pct.toFixed(2)}%`, `%${snap.q_l2_error_pct.toFixed(2)}`)}
            </strong>
          </span>
          <span>
            {t("α err:", "α hata:")}{" "}
            <strong
              className={
                alphaErr < 1
                  ? "text-[#34D399]"
                  : alphaErr < 5
                    ? "text-amber-400"
                    : "text-rose-400"
              }
            >
              {t(`${alphaErr.toFixed(2)}%`, `%${alphaErr.toFixed(2)}`)}
            </strong>
          </span>
          <span className="text-zinc-500">
            {data.wall_sec.toFixed(0)} {t("s", "sn")}
          </span>
        </div>
      </div>

      {/* Continuous Sinusoidal Flux Plot */}
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full overflow-visible">
        {[5000, 15000, 25000].map((qTick) => (
          <g key={qTick}>
            <line
              x1={pad.left}
              x2={W - pad.right}
              y1={toY(qTick)}
              y2={toY(qTick)}
              stroke="rgba(255,255,255,0.06)"
            />
            <text
              x={pad.left - 8}
              y={toY(qTick) + 3.5}
              textAnchor="end"
              fill="#71717a"
              fontSize="10"
              fontFamily="JetBrains Mono, monospace"
            >
              {(qTick / 1000).toFixed(0)} kW
            </text>
          </g>
        ))}

        <path
          d={makePath(data.q_true)}
          fill="none"
          stroke="#22D3EE"
          strokeWidth="2.1"
          strokeDasharray="7 5"
        />
        <path
          d={makePath(snap.q_pred)}
          fill="none"
          stroke="#FF6B2C"
          strokeWidth="2.8"
          strokeLinecap="round"
        />

        {[0, 400, 800, 1200, 1600].map((tv) => (
          <text
            key={tv}
            x={toX(tv)}
            y={H - 8}
            textAnchor="middle"
            fill="#71717a"
            fontSize="10"
            fontFamily="JetBrains Mono, monospace"
          >
            {tv} s
          </text>
        ))}
      </svg>

      {/* Compact Play Scrubber */}
      <div className="mt-4 flex items-center gap-4">
        <button
          onClick={() => {
            if (idx >= snaps.length - 1) setIdx(0);
            setPlaying((p) => !p);
          }}
          className="flex h-9 w-9 shrink-0 items-center justify-center rounded-full bg-[#FF6B2C] text-[#09090b] transition hover:brightness-110"
        >
          {playing ? <Pause className="h-4 w-4" /> : <Play className="h-4 w-4 translate-x-0.5" />}
        </button>
        <input
          type="range"
          className="essay-slider flex-1"
          min={0}
          max={Math.max(0, snaps.length - 1)}
          step={1}
          value={idx}
          onChange={(e) => {
            setPlaying(false);
            setIdx(Number(e.target.value));
          }}
        />
        <span className="font-mono text-xs tabular-nums text-zinc-400">
          <span className={snap.phase === "lbfgs" ? "text-[#34D399]" : "text-zinc-400"}>
            {snap.phase.toUpperCase()}
          </span>{" "}
          {snap.step.toLocaleString()}
        </span>
        <button
          onClick={() => {
            setPlaying(false);
            setIdx(0);
          }}
          className="text-zinc-500 transition hover:text-zinc-200"
        >
          <RotateCcw className="h-3.5 w-3.5" />
        </button>
      </div>

      <div className="flex flex-wrap items-start gap-x-3">
        <CodeToggle
          title={t("View Dual-Network PyTorch Code", "Dual-Network PyTorch Kodunu Gör")}
          filename="engine/pinn_lab/modules/m01_heat_1d/dual_net.py"
          code={DUAL_NET_CODE}
        />
        <DeepDiveToggle>
          <p>
            <strong className="text-zinc-200">
              {t("How we dropped q(t) error from 18% to 8.17%:", "q(t) hatasını %18'den %8.17'ye nasıl indirdik?")}
            </strong>{" "}
            {t(
              "First, aggressive adaptive weights (w_pde = 40) over-smoothed the boundary curve — switching to balanced weights (25, 5, 5) preserved the oscillation. Second, including surface sensors (x ∈ [0, 1]) and clustering collocation points near x = 0 (x = u^1.6) sharpened the boundary gradient ∂T̂/∂x|₀. The mild lag at the final edge t → 1600 s reflects the natural diffusion-attenuation limit of inverse heat conduction.",
              "İlk olarak aşırı büyüyen ağırlıklar (w_pde = 40) sınır eğrisini düzleştiriyordu; dengeli sabit ağırlıklara (25, 5, 5) geçmek salınımı korudu. İkinci olarak yüzey sensörlerini (x ∈ [0, 1]) eklemek ve kollokasyon noktalarını x = 0'a yoğunlaştırmak (x = u^1.6) sınır türevini keskinleştirdi. Son uçtaki (t → 1600 s) hafif gecikme ise ters ısı iletiminin doğal difüzyon sınırıdır."
            )}
          </p>
        </DeepDiveToggle>
      </div>
    </div>
  );
}
