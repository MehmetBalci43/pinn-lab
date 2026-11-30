import { useState } from "react";
import { MathBlock } from "../core/components/MathBlock";
import { useLang } from "../core/i18n";
import { CodeToggle } from "./CodeToggle";
import { DeepDiveToggle } from "./DeepDiveToggle";

type LoopStage = "nn" | "ad" | "loss" | "opt";

const LOOP_CODE = `# One full PINN training iteration (I -> II -> III -> IV)
T_hat = net(torch.cat([x_col, t_col], dim=1))                           # I.  Neural Network
dT_dt = torch.autograd.grad(T_hat, t_col, ones, create_graph=True)[0]   # II. AutoDiff
dT_dx = torch.autograd.grad(T_hat, x_col, ones, create_graph=True)[0]
d2T_dx2 = torch.autograd.grad(dT_dx, x_col, ones, create_graph=True)[0]

f_goveq = dT_dt - alpha * d2T_dx2                                       # III. Physics Loss
f_lbc   = dT_dx_lbc + q_w / k
L_mse   = lam_data * L_data + lam_pde * (f_goveq**2).mean() + lam_bc * (f_lbc**2).mean()

optimizer.zero_grad(); L_mse.backward(); optimizer.step()               # IV. Optimization`;

/**
 * Chapter 4: Animated Complete PINN Training Loop (Billah et al., 2023 Fig. 2).
 * Faithful 4-stage animated diagram:
 *   I.   Neural Network (x_i, t_i) -> sigma layers -> T_hat_i
 *   II.  AD (dT/dx, d2T/dx2, dT/dt)
 *   III. Physics Informed Loss (f_LBC -> L_LBC, f_GovEq -> L_GovEq, Data -> L_Data) -> Total L_MSE
 *   IV.  Optimization (m > M? No -> Update Model Parameters theta, alpha, q_w -> back to NN)
 */
export function ChapterPinnLoop() {
  const { t } = useLang();
  const [stage, setStage] = useState<LoopStage>("loss");

  const stageInfo: Record<
    LoopStage,
    { title: string; body: string; latex: string; color: string }
  > = {
    nn: {
      title: t("I. Neural Network", "I. Yapay Sinir Ağı"),
      body: t(
        "Takes space-time coordinates (x_i, t_i) and maps them through smooth tanh hidden layers to a temperature prediction T̂_i.",
        "Konum ve zaman koordinatlarını (x_i, t_i) alır, pürüzsüz tanh katmanlarından geçirerek sıcaklık tahmini T̂_i üretir."
      ),
      latex: String.raw`\hat{T}_i = \mathcal{N}(x_i, t_i;\, \theta)`,
      color: "#34D399",
    },
    ad: {
      title: t("II. Automatic Differentiation (AD)", "II. Otomatik Türev (AD)"),
      body: t(
        "Instead of finite differences on a mesh, reverse-mode AD differentiates the network graph analytically with respect to x_i and t_i.",
        "Izgara üzerinde sayısal fark almak yerine, otomatik türev ağ grafiğinin x_i ve t_i'ye göre tam analitik türevlerini alır."
      ),
      latex: String.raw`\frac{\partial \hat{T}_i}{\partial x_i},\quad \frac{\partial^2 \hat{T}_i}{\partial x_i^2},\quad \frac{\partial \hat{T}_i}{\partial t_i}`,
      color: "#A78BFA",
    },
    loss: {
      title: t("III. Physics-Informed Composite Loss", "III. Fizik Bilgilendirmeli Bileşik Kayıp"),
      body: t(
        "Derivatives form the boundary residual (f_LBC) and heat equation residual (f_GovEq), while raw T̂_i is compared to sensor data (L_Data). Weighted sum yields L_MSE.",
        "Türevler sınır (f_LBC) ve ısı denklemi (f_GovEq) kalıntılarını oluşturur; doğrudan çıktı T̂_i ise sensör verisiyle (L_Data) birleşip toplam L_MSE kaybını verir."
      ),
      latex: String.raw`\mathcal{L}_{\text{MSE}} = \lambda_{\text{Data}}\mathcal{L}_{\text{Data}} + \lambda_{\text{GovEq}}\mathcal{L}_{\text{GovEq}} + \lambda_{\text{BC}}\mathcal{L}_{\text{BC}}`,
      color: "#FF6B2C",
    },
    opt: {
      title: t("IV. Optimization & Weight Update", "IV. Optimizasyon ve Ağırlık Güncellemesi"),
      body: t(
        "While iteration m ≤ M, gradients flow back to update both network weights θ and unknown physical parameters (α, q_w) simultaneously.",
        "İterasyon m ≤ M iken gradyanlar geriye akarak hem ağ ağırlıklarını (θ) hem de bilinmeyen fiziksel parametreleri (α, q_w) aynı anda günceller."
      ),
      latex: String.raw`\hat{\theta}_m = \hat{\theta}_{m-1} - \eta \frac{\partial \mathcal{L}_{\text{MSE}}}{\partial \hat{\theta}_{m-1}}`,
      color: "#FBBF24",
    },
  };

  const active = stageInfo[stage];

  return (
    <div className="flex flex-col">
      <div className="mb-5 max-w-2xl">
        <div className="font-mono text-xs tracking-[0.16em] text-[#FF6B2C] uppercase">
          {t("Chapter 04", "Bölüm 04")}
        </div>
        <h1 className="mt-2 text-2xl font-semibold tracking-tight text-zinc-100 sm:text-3xl">
          {t(
            "Inside the PINN Loop: From Output to Weight Update",
            "PINN Döngüsü: Çıktıdan Kayba ve Ağırlık Güncellemesine"
          )}
        </h1>
        <p className="mt-2.5 text-base leading-relaxed text-zinc-400">
          {t(
            "Follow a single training iteration: T̂_i branches into automatic derivatives and sensor data, merges into one composite loss L_MSE, and loops back to adjust weights θ and (α, q_w).",
            "Tek bir eğitim adımını izle: ağ çıktısı T̂_i otomatik türevlere ve sensör verisine ayrılır, bileşik kayıp L_MSE'de birleşir ve ağırlıkları (θ, α, q_w) güncellemek için geri döner."
          )}
        </p>
      </div>

      {/* Faithful Animated Billah et al. Fig. 2 SVG */}
      <svg viewBox="0 0 880 390" className="w-full overflow-visible">
        <defs>
          <marker id="arr-gray" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="#71717a" />
          </marker>
          <marker id="arr-purple" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="#A78BFA" />
          </marker>
          <marker id="arr-orange" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="#FF6B2C" />
          </marker>
          <marker id="arr-amber" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="#FBBF24" />
          </marker>
        </defs>

        {/* === STAGE I BOX: Neural Network === */}
        <g onClick={() => setStage("nn")} className="cursor-pointer">
          <text x="155" y="20" textAnchor="middle" fill={stage === "nn" ? "#34D399" : "#a1a1aa"} fontSize="11.5" fontWeight="600" fontFamily="JetBrains Mono, monospace">
            I. Neural Network
          </text>
          <rect
            x="16"
            y="28"
            width="290"
            height="194"
            rx="12"
            fill="rgba(52, 211, 153, 0.04)"
            stroke={stage === "nn" ? "#34D399" : "rgba(255,255,255,0.12)"}
            strokeWidth={stage === "nn" ? "1.8" : "1"}
          />
          {/* Connections */}
          {[92, 158].map((iy) =>
            [62, 104, 146, 188].map((hy) => (
              <line key={`i-${iy}-${hy}`} x1="56" y1={iy} x2="122" y2={hy} stroke="rgba(255,255,255,0.12)" strokeWidth="0.9" />
            ))
          )}
          {[62, 104, 146, 188].map((h1) =>
            [62, 104, 146, 188].map((h2) => (
              <line key={`h-${h1}-${h2}`} x1="146" y1={h1} x2="194" y2={h2} stroke="rgba(255,255,255,0.1)" strokeWidth="0.8" />
            ))
          )}
          {[62, 104, 146, 188].map((hy) => (
            <line key={`o-${hy}`} x1="218" y1={hy} x2="262" y2="125" stroke="rgba(255,107,44,0.28)" strokeWidth="1" />
          ))}

          {/* Input nodes x_i, t_i */}
          <circle cx="44" cy="92" r="14" fill="#121217" stroke="#22D3EE" strokeWidth="1.8" />
          <text x="44" y="96" textAnchor="middle" fill="#E0FAFF" fontSize="11" fontFamily="JetBrains Mono, monospace">xᵢ</text>
          <circle cx="44" cy="158" r="14" fill="#121217" stroke="#22D3EE" strokeWidth="1.8" />
          <text x="44" y="162" textAnchor="middle" fill="#E0FAFF" fontSize="11" fontFamily="JetBrains Mono, monospace">tᵢ</text>

          {/* Hidden sigma nodes */}
          {[134, 206].map((hx) =>
            [62, 104, 146, 188].map((hy) => (
              <g key={`n-${hx}-${hy}`}>
                <circle cx={hx} cy={hy} r="12" fill="#121217" stroke="rgba(52,211,153,0.65)" strokeWidth="1.3" />
                <text x={hx} y={hy + 3.5} textAnchor="middle" fill="#a7f3d0" fontSize="10" fontFamily="JetBrains Mono, monospace">σ</text>
              </g>
            ))
          )}

          {/* Output node T_hat */}
          <circle cx="278" cy="125" r="17" fill="#1c1410" stroke="#FF6B2C" strokeWidth="2.2" />
          <text x="278" y="129" textAnchor="middle" fill="#FFF7CC" fontSize="12" fontWeight="700" fontFamily="JetBrains Mono, monospace">T̂ᵢ</text>
        </g>

        {/* === STAGE II BOX: AD === */}
        <g onClick={() => setStage("ad")} className="cursor-pointer">
          <text x="382" y="20" textAnchor="middle" fill={stage === "ad" ? "#A78BFA" : "#a1a1aa"} fontSize="11.5" fontWeight="600" fontFamily="JetBrains Mono, monospace">
            II. AD
          </text>
          <rect
            x="338"
            y="28"
            width="88"
            height="194"
            rx="12"
            fill="rgba(167, 139, 250, 0.04)"
            stroke={stage === "ad" ? "#A78BFA" : "rgba(255,255,255,0.12)"}
            strokeWidth={stage === "ad" ? "1.8" : "1"}
          />

          {/* Derivative nodes */}
          {[
            { y: 62, label: "∂T̂/∂x" },
            { y: 125, label: "∂²T̂/∂x²" },
            { y: 188, label: "∂T̂/∂t" },
          ].map((d) => (
            <g key={d.label}>
              <circle cx="382" cy={d.y} r="23" fill="#14121d" stroke="rgba(167,139,250,0.75)" strokeWidth="1.4" />
              <text x="382" y={d.y + 3.5} textAnchor="middle" fill="#e9d5ff" fontSize="9.5" fontFamily="JetBrains Mono, monospace">
                {d.label}
              </text>
            </g>
          ))}
        </g>

        {/* === STAGE III BOX: Physics Informed Loss === */}
        <g onClick={() => setStage("loss")} className="cursor-pointer">
          <text x="652" y="20" textAnchor="middle" fill={stage === "loss" ? "#FF6B2C" : "#a1a1aa"} fontSize="11.5" fontWeight="600" fontFamily="JetBrains Mono, monospace">
            III. Physics Informed Loss
          </text>
          <rect
            x="448"
            y="28"
            width="414"
            height="194"
            rx="12"
            fill="rgba(255, 107, 44, 0.035)"
            stroke={stage === "loss" ? "#FF6B2C" : "rgba(255,255,255,0.12)"}
            strokeWidth={stage === "loss" ? "1.8" : "1"}
          />

          {/* LBC Residual -> L_LBC */}
          <rect x="466" y="44" width="166" height="36" rx="7" fill="#121217" stroke="rgba(167,139,250,0.45)" />
          <text x="549" y="66" textAnchor="middle" fill="#e4e4e7" fontSize="10.5" fontFamily="JetBrains Mono, monospace">
            f_LBC = ∂T̂/∂x + q_w/k
          </text>
          <rect x="662" y="44" width="170" height="36" rx="7" fill="#18121f" stroke="rgba(225,29,72,0.6)" />
          <text x="747" y="66" textAnchor="middle" fill="#fda4af" fontSize="10.5" fontFamily="JetBrains Mono, monospace">
            L_LBC = MSE(f_LBC)
          </text>

          {/* GovEq Residual -> L_GovEq */}
          <rect x="466" y="106" width="184" height="38" rx="7" fill="#121217" stroke="rgba(167,139,250,0.45)" />
          <text x="558" y="129" textAnchor="middle" fill="#e4e4e7" fontSize="10.5" fontFamily="JetBrains Mono, monospace">
            f_GovEq = ∂T̂/∂t − α∂²T̂/∂x²
          </text>
          <rect x="576" y="166" width="256" height="38" rx="7" fill="#18121f" stroke="rgba(255,107,44,0.6)" />
          <text x="704" y="189" textAnchor="middle" fill="#fdba74" fontSize="10.5" fontFamily="JetBrains Mono, monospace">
            L_GovEq = MSE(f_GovEq)
          </text>

          {/* Data Loss Box */}
          <rect x="520" y="242" width="312" height="40" rx="8" fill="#111920" stroke="#22D3EE" strokeWidth="1.4" />
          <text x="676" y="266" textAnchor="middle" fill="#E0FAFF" fontSize="11" fontFamily="JetBrains Mono, monospace">
            L_Data = (1/N) Σ (Tᵢ − T̂ᵢ)²
          </text>

          {/* Total Loss Box */}
          <rect x="466" y="308" width="396" height="44" rx="9" fill="#211216" stroke="#FF6B2C" strokeWidth="1.8" />
          <text x="664" y="334" textAnchor="middle" fill="#FFF7CC" fontSize="11.5" fontWeight="600" fontFamily="JetBrains Mono, monospace">
            L_MSE = λ_Data·L_Data + λ_GovEq·L_GovEq + λ_BC·L_BC
          </text>
        </g>

        {/* === STAGE IV BOX: Optimization === */}
        <g onClick={() => setStage("opt")} className="cursor-pointer">
          <text x="68" y="254" textAnchor="middle" fill={stage === "opt" ? "#FBBF24" : "#a1a1aa"} fontSize="11.5" fontWeight="600" fontFamily="JetBrains Mono, monospace">
            IV. Optimization
          </text>
          <rect
            x="16"
            y="264"
            width="380"
            height="112"
            rx="12"
            fill="rgba(251, 191, 36, 0.04)"
            stroke={stage === "opt" ? "#FBBF24" : "rgba(255,255,255,0.12)"}
            strokeWidth={stage === "opt" ? "1.8" : "1"}
          />

          {/* Parameter update box */}
          <rect x="34" y="286" width="218" height="44" rx="8" fill="#17150e" stroke="rgba(251,191,36,0.7)" strokeWidth="1.4" />
          <text x="143" y="305" textAnchor="middle" fill="#fde68a" fontSize="10.5" fontWeight="600" fontFamily="JetBrains Mono, monospace">
            θₘ = θₘ₋₁ − η · ∂L_MSE/∂θ
          </text>
          <text x="143" y="321" textAnchor="middle" fill="#a1a1aa" fontSize="9.5" fontFamily="JetBrains Mono, monospace">
            + (α, q_w) Adam → L-BFGS
          </text>

          {/* Decision diamond m > M */}
          <polygon points="334,284 374,308 334,332 294,308" fill="#1c1910" stroke="#FBBF24" strokeWidth="1.4" />
          <text x="334" y="311.5" textAnchor="middle" fill="#fef3c7" fontSize="10" fontWeight="600" fontFamily="JetBrains Mono, monospace">
            m &gt; M
          </text>
          <text x="275" y="279" fill="#71717a" fontSize="9.5" fontFamily="JetBrains Mono, monospace">Yes → End</text>
          <text x="238" y="367" textAnchor="middle" fill="#FBBF24" fontSize="9.5" fontFamily="JetBrains Mono, monospace">No · Update Model Parameters</text>
        </g>

        {/* === FLOW ARROWS === */}
        {/* T_hat -> 3 AD circles */}
        <path id="e-ad1" d="M 295 120 L 357 68" fill="none" stroke="rgba(167,139,250,0.45)" strokeWidth="1.4" markerEnd="url(#arr-purple)" />
        <path id="e-ad2" d="M 296 125 L 357 125" fill="none" stroke="rgba(167,139,250,0.45)" strokeWidth="1.4" markerEnd="url(#arr-purple)" />
        <path id="e-ad3" d="M 295 130 L 357 182" fill="none" stroke="rgba(167,139,250,0.45)" strokeWidth="1.4" markerEnd="url(#arr-purple)" />

        {/* AD -> Residuals */}
        <path id="e-lbc" d="M 406 62 L 464 62" fill="none" stroke="rgba(167,139,250,0.5)" strokeWidth="1.4" markerEnd="url(#arr-purple)" />
        <path id="e-gov1" d="M 406 125 L 464 125" fill="none" stroke="rgba(167,139,250,0.5)" strokeWidth="1.4" markerEnd="url(#arr-purple)" />
        <path id="e-gov2" d="M 405 186 L 464 134" fill="none" stroke="rgba(167,139,250,0.5)" strokeWidth="1.4" markerEnd="url(#arr-purple)" />

        {/* Residuals -> Losses */}
        <path id="e-l1" d="M 632 62 L 660 62" fill="none" stroke="rgba(255,107,44,0.5)" strokeWidth="1.4" markerEnd="url(#arr-orange)" />
        <path id="e-l2" d="M 650 125 L 680 125 L 680 164" fill="none" stroke="rgba(255,107,44,0.5)" strokeWidth="1.4" markerEnd="url(#arr-orange)" />

        {/* T_hat -> Data Loss */}
        <path id="e-data" d="M 278 142 L 278 262 L 518 262" fill="none" stroke="rgba(34,211,238,0.5)" strokeWidth="1.5" markerEnd="url(#arr-gray)" />
        <text x="488" y="256" fill="#22D3EE" fontSize="9.5" fontFamily="JetBrains Mono, monospace">Data</text>

        {/* All 3 losses merge into Total Loss */}
        <path id="e-merge" d="M 832 62 L 850 62 L 850 306" fill="none" stroke="rgba(255,107,44,0.55)" strokeWidth="1.5" markerEnd="url(#arr-orange)" />
        <path d="M 832 185 L 850 185" fill="none" stroke="rgba(255,107,44,0.55)" strokeWidth="1.5" />
        <path d="M 832 262 L 850 262" fill="none" stroke="rgba(34,211,238,0.55)" strokeWidth="1.5" />

        {/* Total Loss -> Decision Diamond -> Update -> Back to NN */}
        <path id="e-opt1" d="M 466 330 L 420 330 L 420 308 L 376 308" fill="none" stroke="rgba(251,191,36,0.65)" strokeWidth="1.6" markerEnd="url(#arr-amber)" />
        <path id="e-opt2" d="M 334 332 L 334 352 L 143 352 L 143 332" fill="none" stroke="rgba(251,191,36,0.65)" strokeWidth="1.6" markerEnd="url(#arr-amber)" />
        <path id="e-back" d="M 143 286 L 143 224" fill="none" stroke="#34D399" strokeWidth="2" strokeDasharray="5 3" markerEnd="url(#arr-amber)" />

        {/* === ANIMATED PULSES FLOWING THROUGH THE ENTIRE LOOP === */}
        <circle r="3.2" fill="#e9d5ff"><animateMotion dur="2.2s" repeatCount="indefinite"><mpath href="#e-ad1" /></animateMotion></circle>
        <circle r="3.2" fill="#e9d5ff"><animateMotion dur="2.2s" begin="0.3s" repeatCount="indefinite"><mpath href="#e-ad2" /></animateMotion></circle>
        <circle r="3.2" fill="#e9d5ff"><animateMotion dur="2.2s" begin="0.6s" repeatCount="indefinite"><mpath href="#e-ad3" /></animateMotion></circle>
        <circle r="3.2" fill="#22D3EE"><animateMotion dur="2.8s" repeatCount="indefinite"><mpath href="#e-data" /></animateMotion></circle>
        <circle r="3.4" fill="#FFF7CC"><animateMotion dur="2.6s" begin="0.8s" repeatCount="indefinite"><mpath href="#e-merge" /></animateMotion></circle>
        <circle r="3.5" fill="#FBBF24"><animateMotion dur="2.4s" begin="1.2s" repeatCount="indefinite"><mpath href="#e-opt1" /></animateMotion></circle>
        <circle r="3.5" fill="#FBBF24"><animateMotion dur="2.4s" begin="1.6s" repeatCount="indefinite"><mpath href="#e-opt2" /></animateMotion></circle>
        <circle r="3.8" fill="#34D399"><animateMotion dur="1.8s" begin="2.0s" repeatCount="indefinite"><mpath href="#e-back" /></animateMotion></circle>
      </svg>

      {/* Interactive Stage Explainer Strip */}
      <div className="mt-3 border-t border-white/[0.08] pt-4">
        <div className="flex flex-wrap gap-2 font-mono text-xs">
          {(["nn", "ad", "loss", "opt"] as LoopStage[]).map((k) => (
            <button
              key={k}
              onClick={() => setStage(k)}
              className={`rounded-full px-3 py-1 transition ${
                stage === k
                  ? "bg-white/10 text-zinc-100 ring-1 ring-white/25"
                  : "text-zinc-500 hover:text-zinc-300"
              }`}
            >
              {stageInfo[k].title}
            </button>
          ))}
        </div>

        <div className="mt-3 flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
          <p className="max-w-xl text-sm leading-relaxed text-zinc-400">
            {active.body}
          </p>
          <div className="shrink-0 overflow-x-auto text-sm" style={{ color: active.color }}>
            <MathBlock latex={active.latex} />
          </div>
        </div>
      </div>

      <div className="flex flex-wrap items-start gap-x-3">
        <CodeToggle
          title={t("View PyTorch Loop Code", "PyTorch Eğitim Döngüsü Kodunu Gör")}
          filename="engine/pinn_lab/core/trainer.py"
          code={LOOP_CODE}
        />
        <DeepDiveToggle>
          <p>
            <strong className="text-zinc-200">
              {t("Why this beats classic black-box ML:", "Klasik kara-kutu ML'den farkı:")}
            </strong>{" "}
            {t(
              "A standard neural network only minimizes L_Data. Here, L_GovEq and L_LBC act as soft physical laws evaluated at thousands of unlabeled interior and boundary points. Because α and q_w are registered as trainable parameters, backpropagating through L_MSE pulls them toward the true material values automatically.",
              "Standart bir yapay sinir ağı sadece L_Data'yı küçültür. Burada L_GovEq ve L_LBC etiketsiz binlerce iç ve sınır noktasında fizik yasası olarak devreye girer. α ve q_w eğitilebilir parametre olarak tanımlandığı için, L_MSE'den geri akan gradyan onları otomatik olarak gerçek değerine çeker."
            )}
          </p>
        </DeepDiveToggle>
      </div>
    </div>
  );
}
