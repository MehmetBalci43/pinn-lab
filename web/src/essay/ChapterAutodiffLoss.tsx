import { useMemo, useState } from "react";
import { Cpu } from "lucide-react";
import { MathBlock } from "../core/components/MathBlock";
import { evaluateLiveMLP, LiveMLPBundle } from "../core/utils/liveMLP";
import { CodeToggle } from "./CodeToggle";

interface ChapterAutodiffLossProps {
  liveMLP: LiveMLPBundle;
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
 * Bölüm 04: Canlı Fizik Dedektörü — REAL IN-BROWSER PyTorch MLP + Exact Analytical Autodiff!
 * Evaluates trained PyTorch weights directly in TypeScript via forward-mode tanh Jet propagation
 * at ANY continuous (x, t) coordinate with zero precomputed grid interpolation.
 */
export function ChapterAutodiffLoss({ liveMLP }: ChapterAutodiffLossProps) {
  const [probeMode, setProbeMode] = useState<"early" | "converged">("early");
  const [xPhys, setXPhys] = useState<number>(0.08);
  const [tPhys, setTPhys] = useState<number>(2100);

  const ckpt = probeMode === "early" ? liveMLP.early : liveMLP.converged;

  // LIVE IN-BROWSER NEURAL NETWORK FORWARD + EXACT ANALYTICAL 1st & 2nd DERIVATIVES
  const live = useMemo(
    () => evaluateLiveMLP(liveMLP, ckpt, xPhys, tPhys),
    [liveMLP, ckpt, xPhys, tPhys]
  );

  // Sample 65 continuous points directly from the live in-browser MLP to draw T̂(x, t)
  const profile = useMemo(() => {
    const pts: { x: number; T: number }[] = [];
    for (let i = 0; i <= 64; i++) {
      const x = i / 64;
      pts.push({ x, T: evaluateLiveMLP(liveMLP, ckpt, x, tPhys).T });
    }
    return pts;
  }, [liveMLP, ckpt, tPhys]);

  const residualPct = Math.min(100, (live.residual / 0.008) * 100);
  const isBalanced = live.residual < 0.0006;

  const yMax = Math.max(25, ...profile.map((p) => p.T)) * 1.12;
  const W = 760;
  const H = 148;
  const pad = { top: 16, right: 20, bottom: 26, left: 46 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;
  const toX = (x: number) => pad.left + x * plotW;
  const toY = (v: number) => pad.top + plotH * (1 - Math.max(0, v) / yMax);

  const curvePath = profile
    .map((p, i) => `${i === 0 ? "M" : "L"}${toX(p.x).toFixed(1)},${toY(p.T).toFixed(1)}`)
    .join(" ");

  return (
    <div className="flex flex-col">
      <div className="mb-5 flex flex-wrap items-end justify-between gap-4">
        <div className="max-w-2xl">
          <div className="flex items-center gap-2.5">
            <span className="font-mono text-xs tracking-[0.16em] text-[#FF6B2C] uppercase">
              Bölüm 04
            </span>
            <span className="inline-flex items-center gap-1 rounded-full bg-[#34D399]/10 px-2.5 py-0.5 font-mono text-[10px] text-[#34D399] ring-1 ring-[#34D399]/30">
              <Cpu className="h-3 w-3" />
              Canlı Tarayıcı MLP · Tam Analitik Türev
            </span>
          </div>
          <h1 className="mt-2 text-2xl font-semibold tracking-tight text-zinc-100 sm:text-3xl">
            Canlı Fizik Dedektörü: Gerçek Sinir Ağı & AutoDiff
          </h1>
          <p className="mt-2.5 text-base leading-relaxed text-zinc-400">
            Bu ekranda önceden kaydedilmiş ızgara yok: eğitilmiş PyTorch ağırlıkları
            doğrudan tarayıcında çalışıyor. <MathBlock latex="(x, t)" /> kaydırıcılarını
            oynattığında tam analitik <MathBlock latex="\tanh" /> türevleri anlık hesaplanır.
          </p>
        </div>

        <div className="flex items-center gap-1 rounded-full border border-white/10 bg-white/[0.03] p-1 font-mono text-xs">
          <button
            onClick={() => setProbeMode("early")}
            className={`rounded-full px-3.5 py-1.5 transition ${
              probeMode === "early"
                ? "bg-rose-500/15 font-semibold text-rose-400 ring-1 ring-rose-500/50"
                : "text-zinc-400 hover:text-zinc-200"
            }`}
          >
            Eğitim Başı (Adım {liveMLP.early.step})
          </button>
          <button
            onClick={() => setProbeMode("converged")}
            className={`rounded-full px-3.5 py-1.5 transition ${
              probeMode === "converged"
                ? "bg-[#34D399]/15 font-semibold text-[#34D399] ring-1 ring-[#34D399]/50"
                : "text-zinc-400 hover:text-zinc-200"
            }`}
          >
            Eğitim Sonu (Adım {liveMLP.converged.step})
          </button>
        </div>
      </div>

      {/* Live MLP Curve */}
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full overflow-visible">
        <line x1={pad.left} x2={W - pad.right} y1={pad.top + plotH} y2={pad.top + plotH} stroke="rgba(255,255,255,0.12)" />
        <path d={curvePath} fill="none" stroke="#FF6B2C" strokeWidth="2.4" />
        <line
          x1={toX(xPhys)}
          x2={toX(xPhys)}
          y1={pad.top}
          y2={pad.top + plotH}
          stroke="#22D3EE"
          strokeWidth="1.4"
          strokeDasharray="4 3"
        />
        <circle
          cx={toX(xPhys)}
          cy={toY(live.T)}
          r="6"
          fill="#22D3EE"
          stroke="#09090b"
          strokeWidth="2"
        />
        <text
          x={Math.min(W - 110, Math.max(110, toX(xPhys)))}
          y={pad.top - 2}
          textAnchor="middle"
          fill="#22D3EE"
          fontSize="11"
          fontFamily="JetBrains Mono, monospace"
        >
          ({xPhys.toFixed(2)} m, {tPhys.toFixed(0)} s) → T̂ = {live.T.toFixed(2)}°C
        </text>
        <text x={pad.left} y={H - 6} fill="#71717a" fontSize="10" fontFamily="JetBrains Mono, monospace">
          0.0 m
        </text>
        <text x={W - pad.right} y={H - 6} textAnchor="end" fill="#71717a" fontSize="10" fontFamily="JetBrains Mono, monospace">
          1.0 m
        </text>
      </svg>

      {/* Continuous (x, t) Sliders */}
      <div className="mt-2 grid grid-cols-1 gap-6 sm:grid-cols-2">
        <div className="flex items-center gap-3">
          <span className="w-20 font-mono text-xs text-zinc-500">x = {xPhys.toFixed(2)}m</span>
          <input
            type="range"
            className="essay-slider flex-1"
            min={0.02}
            max={0.98}
            step={0.01}
            value={xPhys}
            onChange={(e) => setXPhys(parseFloat(e.target.value))}
          />
        </div>
        <div className="flex items-center gap-3">
          <span className="w-20 font-mono text-xs text-zinc-500">t = {tPhys.toFixed(0)}s</span>
          <input
            type="range"
            className="essay-slider flex-1"
            min={100}
            max={3500}
            step={25}
            value={tPhys}
            onChange={(e) => setTPhys(parseFloat(e.target.value))}
          />
        </div>
      </div>

      {/* Live Analytical Autodiff Balance */}
      <div className="mt-6 grid grid-cols-1 gap-4 border-t border-white/[0.08] pt-5 sm:grid-cols-3">
        <div>
          <div className="font-mono text-[11px] text-zinc-500">
            Sol Taraf · <MathBlock latex={String.raw`\partial \hat{T} / \partial t`} />
          </div>
          <div className="mt-1 font-mono text-xl font-bold tabular-nums text-[#22D3EE]">
            {(live.lhs * 1000).toFixed(3)}{" "}
            <span className="text-xs font-normal text-zinc-500">m°C/s</span>
          </div>
          <div className="mt-0.5 text-[11px] text-zinc-500">Analitik zaman türevi</div>
        </div>

        <div>
          <div className="font-mono text-[11px] text-zinc-500">
            Sağ Taraf · <MathBlock latex={String.raw`\alpha\,\partial^2 \hat{T} / \partial x^2`} />
          </div>
          <div className="mt-1 font-mono text-xl font-bold tabular-nums text-[#FF6B2C]">
            {(live.rhs * 1000).toFixed(3)}{" "}
            <span className="text-xs font-normal text-zinc-500">m°C/s</span>
          </div>
          <div className="mt-0.5 text-[11px] text-zinc-500">Analitik 2. uzay türevi × α</div>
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
            {(live.residual * 1000).toFixed(3)}{" "}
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
