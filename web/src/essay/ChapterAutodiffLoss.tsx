import { useState } from "react";
import { MathBlock } from "../core/components/MathBlock";
import { CodeToggle } from "./CodeToggle";

type StageId = "autodiff" | "loss" | "backprop";

const STAGE_DETAILS: Record<
  StageId,
  { title: string; latex: string; explanation: string; color: string }
> = {
  autodiff: {
    title: "1. Otomatik Türev (AutoDiff)",
    latex: String.raw`\frac{\partial \hat{T}}{\partial t}, \quad \frac{\partial \hat{T}}{\partial x}, \quad \frac{\partial^2 \hat{T}}{\partial x^2}`,
    explanation:
      "Sayısal fark (finite difference) kullanmak yerine PyTorch hesaplama grafiği üzerinden tam analitik türev alınır. create_graph=True sayesinde ikinci türevin içinden tekrar geri yayılım yapılabilir.",
    color: "#22D3EE",
  },
  loss: {
    title: "2. Ağırlıklı Fizik Kaybı (Composite Loss)",
    latex: String.raw`\mathcal{L} = 10\,\mathcal{L}_{\text{Data}} + 10\,\mathcal{L}_{\text{PDE}} + 1\,\mathcal{L}_{\text{LBC}} + 1\,\mathcal{L}_{\text{RBC}} + 1\,\mathcal{L}_{\text{IC}}`,
    explanation:
      "Ağ sadece sensör verisine (Data) değil; içeride ısı denklemine (PDE), sol duvarda ısı akısına (LBC) ve sağ duvarda yalıtıma (RBC) uymadığı her noktada cezalandırılır.",
    color: "#FF6B2C",
  },
  backprop: {
    title: "3. Geri Yayılım & Ters Parametre Güncellemesi",
    latex: String.raw`\theta \leftarrow \theta - \eta \frac{\partial \mathcal{L}}{\partial \theta}, \qquad (\alpha, q_w) \leftarrow (\alpha, q_w) - \eta \frac{\partial \mathcal{L}}{\partial (\alpha, q_w)}`,
    explanation:
      "Sihirli nokta: α ve q_w de tıpkı bir nöron ağırlığı gibi nn.Parameter tanımlanır. Kayıp geri akarken hem ağı hem de bilinmeyen fiziksel sabitleri aynı anda doğru değere çeker.",
    color: "#34D399",
  },
};

const AUTODIFF_CODE = `# 1) İç noktalarda Otomatik Türev (create_graph=True kritik!)
T_col = self.net(torch.cat([x_col, t_col], dim=1))
dT_dt = torch.autograd.grad(T_col, t_col, grad_outputs=ones, create_graph=True)[0]
dT_dx = torch.autograd.grad(T_col, x_col, grad_outputs=ones, create_graph=True)[0]
d2T_dx2 = torch.autograd.grad(dT_dx, x_col, grad_outputs=ones, create_graph=True)[0]

# 2) Fizik Kalıntıları (Boyutsuz Fourier sayısı p_alpha ve akı p_qw)
loss_pde = torch.mean((dT_dt - self.p_alpha * d2T_dx2) ** 2)
loss_lbc = torch.mean((dT_dx_lbc + self.p_qw) ** 2)
loss_data = torch.mean((T_pred_data - T_data) ** 2)

# 3) Ağırlıklı Toplam Kayıp & Geri Yayılım (θ, α, q_w birlikte güncellenir)
total_loss = 10.0 * loss_data + 10.0 * loss_pde + 1.0 * loss_lbc
total_loss.backward()`;

/**
 * Bölüm 04: Otomatik Türev → Fizik Kaybı → Geri Yayılım
 * Animated SVG computational graph with flowing signal/gradient pulses + clickable stage formulas.
 */
export function ChapterAutodiffLoss() {
  const [stage, setStage] = useState<StageId>("autodiff");
  const detail = STAGE_DETAILS[stage];

  return (
    <div className="flex flex-col">
      <div className="mb-6 max-w-2xl">
        <div className="font-mono text-xs tracking-[0.16em] text-[#FF6B2C] uppercase">
          Bölüm 04
        </div>
        <h1 className="mt-2 text-2xl font-semibold tracking-tight text-zinc-100 sm:text-3xl">
          Çıktıdan Kayba, Oradan Optimizasyona
        </h1>
        <p className="mt-3 text-base leading-relaxed text-zinc-400">
          Ağın çıktısı <MathBlock latex="\hat{T}" /> doğrudan kayba gitmez; önce{" "}
          <span className="text-[#22D3EE]">otomatik türevden</span> geçip fizik
          denklemini test eder, ardından <span className="text-[#34D399]">gradyanlar</span>{" "}
          geriye akarak hem ağı hem de <MathBlock latex="(\alpha, q_w)" /> değerlerini günceller.
        </p>
      </div>

      {/* Animated Computational Graph SVG */}
      <svg viewBox="0 0 820 265" className="w-full overflow-visible">
        <defs>
          <marker id="arrow-cyan" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="#22D3EE" />
          </marker>
          <marker id="arrow-orange" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="#FF6B2C" />
          </marker>
          <marker id="arrow-green" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="#34D399" />
          </marker>
        </defs>

        {/* Forward Edges: T_hat -> AutoDiff branches */}
        <path id="p-top" d="M 140 105 C 195 105, 200 45, 260 45" fill="none" stroke="rgba(34,211,238,0.35)" strokeWidth="1.6" markerEnd="url(#arrow-cyan)" />
        <path id="p-mid" d="M 140 105 L 260 105" fill="none" stroke="rgba(34,211,238,0.35)" strokeWidth="1.6" markerEnd="url(#arrow-cyan)" />
        <path id="p-bot" d="M 140 105 C 195 105, 200 165, 260 165" fill="none" stroke="rgba(34,211,238,0.35)" strokeWidth="1.6" markerEnd="url(#arrow-cyan)" />

        {/* Forward Edges: AutoDiff -> Composite Loss */}
        <path id="l-top" d="M 415 45 C 470 45, 475 105, 535 105" fill="none" stroke="rgba(255,107,44,0.35)" strokeWidth="1.6" markerEnd="url(#arrow-orange)" />
        <path id="l-mid" d="M 415 105 L 535 105" fill="none" stroke="rgba(255,107,44,0.35)" strokeWidth="1.6" markerEnd="url(#arrow-orange)" />
        <path id="l-bot" d="M 415 165 C 470 165, 475 105, 535 105" fill="none" stroke="rgba(255,107,44,0.35)" strokeWidth="1.6" markerEnd="url(#arrow-orange)" />

        {/* Backward Gradient Loop: Loss -> Backprop -> Updates (θ, α, q_w) */}
        <path
          id="back-arc"
          d="M 655 145 C 655 232, 85 232, 85 148"
          fill="none"
          stroke="#34D399"
          strokeWidth="2"
          strokeDasharray="6 4"
          opacity="0.75"
          markerEnd="url(#arrow-green)"
        />

        {/* Animated Data Pulses along Forward & Backward paths */}
        <circle r="3.2" fill="#E0FAFF">
          <animateMotion dur="2.1s" repeatCount="indefinite"><mpath href="#p-top" /></animateMotion>
        </circle>
        <circle r="3.2" fill="#E0FAFF">
          <animateMotion dur="2.1s" begin="0.35s" repeatCount="indefinite"><mpath href="#p-mid" /></animateMotion>
        </circle>
        <circle r="3.2" fill="#E0FAFF">
          <animateMotion dur="2.1s" begin="0.7s" repeatCount="indefinite"><mpath href="#p-bot" /></animateMotion>
        </circle>
        <circle r="3.2" fill="#FFF7CC">
          <animateMotion dur="2.1s" begin="0.9s" repeatCount="indefinite"><mpath href="#l-top" /></animateMotion>
        </circle>
        <circle r="3.2" fill="#FFF7CC">
          <animateMotion dur="2.1s" begin="1.1s" repeatCount="indefinite"><mpath href="#l-mid" /></animateMotion>
        </circle>
        <circle r="3.2" fill="#FFF7CC">
          <animateMotion dur="2.1s" begin="1.3s" repeatCount="indefinite"><mpath href="#l-bot" /></animateMotion>
        </circle>
        <circle r="3.8" fill="#34D399">
          <animateMotion dur="2.8s" repeatCount="indefinite"><mpath href="#back-arc" /></animateMotion>
        </circle>

        {/* Node 1: Network Output T_hat */}
        <g>
          <rect x="24" y="68" width="116" height="74" rx="10" fill="#121217" stroke="rgba(255,255,255,0.22)" strokeWidth="1.4" />
          <text x="82" y="96" textAnchor="middle" fill="#FF6B2C" fontSize="14" fontWeight="700" fontFamily="JetBrains Mono, monospace">
            T̂(x, t; θ)
          </text>
          <text x="82" y="116" textAnchor="middle" fill="#a1a1aa" fontSize="10" fontFamily="JetBrains Mono, monospace">
            Ağ Çıktısı
          </text>
          <text x="82" y="131" textAnchor="middle" fill="#71717a" fontSize="9" fontFamily="JetBrains Mono, monospace">
            + (α, q_w)
          </text>
        </g>

        {/* Node 2: AutoDiff Branches (Clickable) */}
        <g onClick={() => setStage("autodiff")} className="cursor-pointer">
          <rect
            x="262"
            y="24"
            width="152"
            height="42"
            rx="8"
            fill="#121217"
            stroke={stage === "autodiff" ? "#22D3EE" : "rgba(34,211,238,0.35)"}
            strokeWidth={stage === "autodiff" ? "2" : "1.2"}
          />
          <text x="338" y="49" textAnchor="middle" fill="#E0FAFF" fontSize="11.5" fontFamily="JetBrains Mono, monospace">
            T̂ − T_sensör (Data)
          </text>

          <rect
            x="262"
            y="84"
            width="152"
            height="42"
            rx="8"
            fill="#121217"
            stroke={stage === "autodiff" ? "#22D3EE" : "rgba(34,211,238,0.35)"}
            strokeWidth={stage === "autodiff" ? "2" : "1.2"}
          />
          <text x="338" y="109" textAnchor="middle" fill="#E0FAFF" fontSize="11.5" fontFamily="JetBrains Mono, monospace">
            ∂T̂/∂t − α·∂²T̂/∂x²
          </text>

          <rect
            x="262"
            y="144"
            width="152"
            height="42"
            rx="8"
            fill="#121217"
            stroke={stage === "autodiff" ? "#22D3EE" : "rgba(34,211,238,0.35)"}
            strokeWidth={stage === "autodiff" ? "2" : "1.2"}
          />
          <text x="338" y="169" textAnchor="middle" fill="#E0FAFF" fontSize="11.5" fontFamily="JetBrains Mono, monospace">
            ∂T̂/∂x|₀ + q_w / k
          </text>
        </g>

        {/* Node 3: Composite Weighted Loss (Clickable) */}
        <g onClick={() => setStage("loss")} className="cursor-pointer">
          <rect
            x="538"
            y="64"
            width="235"
            height="82"
            rx="10"
            fill="#121217"
            stroke={stage === "loss" ? "#FF6B2C" : "rgba(255,107,44,0.4)"}
            strokeWidth={stage === "loss" ? "2" : "1.3"}
          />
          <text x="655" y="92" textAnchor="middle" fill="#FF6B2C" fontSize="12.5" fontWeight="700" fontFamily="JetBrains Mono, monospace">
            Toplam Fizik Kaybı (L)
          </text>
          <text x="655" y="114" textAnchor="middle" fill="#e4e4e7" fontSize="10.5" fontFamily="JetBrains Mono, monospace">
            10·L_Data + 10·L_PDE + 1·L_BC
          </text>
          <text x="655" y="133" textAnchor="middle" fill="#71717a" fontSize="9.5" fontFamily="JetBrains Mono, monospace">
            (Tıkla: formülü incele)
          </text>
        </g>

        {/* Bottom Backprop Label (Clickable) */}
        <g onClick={() => setStage("backprop")} className="cursor-pointer">
          <rect
            x="265"
            y="214"
            width="290"
            height="32"
            rx="16"
            fill="#09090b"
            stroke={stage === "backprop" ? "#34D399" : "rgba(52,211,153,0.45)"}
            strokeWidth={stage === "backprop" ? "1.8" : "1.2"}
          />
          <text x="410" y="234" textAnchor="middle" fill="#34D399" fontSize="11" fontWeight="600" fontFamily="JetBrains Mono, monospace">
            ← Geri Yayılım: ∂L/∂θ, ∂L/∂α, ∂L/∂q_w
          </text>
        </g>
      </svg>

      {/* Focused Stage Selector & Formula Explanation */}
      <div className="mt-4 border-t border-white/[0.08] pt-5">
        <div className="flex flex-wrap items-center gap-2 font-mono text-xs">
          {(["autodiff", "loss", "backprop"] as StageId[]).map((id) => (
            <button
              key={id}
              onClick={() => setStage(id)}
              className={`rounded-full px-3.5 py-1.5 transition ${
                stage === id
                  ? "bg-white/10 text-zinc-100 ring-1 ring-white/25"
                  : "text-zinc-500 hover:text-zinc-300"
              }`}
            >
              {STAGE_DETAILS[id].title}
            </button>
          ))}
        </div>

        <div className="mt-4 flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
          <p className="max-w-xl text-sm leading-relaxed text-zinc-400">
            {detail.explanation}
          </p>
          <div className="shrink-0 overflow-x-auto text-sm" style={{ color: detail.color }}>
            <MathBlock latex={detail.latex} />
          </div>
        </div>
      </div>

      <CodeToggle
        title="PyTorch AutoDiff & Kayıp Kodunu Gör"
        filename="engine/pinn_lab/modules/m01_heat_1d/model.py"
        code={AUTODIFF_CODE}
      />
    </div>
  );
}
