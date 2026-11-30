import { useState } from "react";
import { useLang } from "../core/i18n";
import { LoadedExperiment } from "../core/types/experiment";
import { CodeToggle } from "./CodeToggle";
import { DeepDiveToggle } from "./DeepDiveToggle";
import { EssayPlot1D } from "./EssayPlot1D";

const LBFGS_CODE = `# 1) Non-dimensionalization: bring all parameters to O(1) scale
Fo_init = init_alpha * t_max / (L ** 2)        # ~0.355 (instead of 1e-5!)
q_hat_init = init_q_w * L / (k * T_ref)        # ~1.406 (instead of 1e4!)
self.p_alpha = nn.Parameter(torch.tensor(Fo_init, dtype=torch.float64))
self.p_qw    = nn.Parameter(torch.tensor(q_hat_init, dtype=torch.float64))

# 2) Two-stage optimization: Adam (warmup) -> L-BFGS (precision lock)
lbfgs = torch.optim.LBFGS(
    params, lr=1.0, max_iter=20, max_eval=30,
    history_size=50, line_search_fn="strong_wolfe"
)
def closure():
    lbfgs.zero_grad(set_to_none=True)
    loss, _ = problem.compute_losses()
    loss.backward()
    return loss
lbfgs.step(closure)`;

interface Chapter5Props {
  experiments: Record<string, LoadedExperiment>;
}

/**
 * Chapter 09: Why Is It So Fast? (64s vs 11.1h Ablation Benchmark)
 */
export function Chapter5Benchmark({ experiments }: Chapter5Props) {
  const { t } = useLang();
  const [selectedId, setSelectedId] = useState<string>("clean_adam_lbfgs");

  const choices = [
    {
      id: "clean_adam_lbfgs",
      title: t("Our Method", "Bizim Yöntem"),
      tag: t("64 s · 0.10% err", "64 sn · %0.10 hata"),
      tone: "emerald" as const,
      note: t(
        "Fourier non-dimensionalization + Adam + L-BFGS reduced the paper's 11.1-hour (3M Adam) run to 64 seconds on a laptop CPU.",
        "Fourier boyutsuzlaştırması + Adam + L-BFGS ile makaledeki 11.1 saatlik (3M Adam) eğitim dizüstü CPU'da 64 saniyede yakınsadı."
      ),
    },
    {
      id: "unnormalized_adam",
      title: t("Without Scaling", "Boyutsuzlaştırma Olmadan"),
      tag: t("Collapse · 109% err", "Çöküş · %109 hata"),
      tone: "rose" as const,
      note: t(
        "Raw units (t ∈ [0, 3600], q_w ~ 10⁴) saturate tanh layers and create 10⁸× scale mismatch, stalling Adam for millions of steps.",
        "Ham birimler (t ∈ [0, 3600], q_w ~ 10⁴) tanh katmanlarını doyurur; 10⁸ kat ölçek farkı yüzünden ağ kilitlenir ve milyonlarca adım gerekir."
      ),
    },
    {
      id: "sensor_stress_right_half",
      title: t("Right-Half Sensors Only", "Sadece Sağ Yarıda Sensör"),
      tag: t("Stress Test · 8.7% err", "Stres Testi · %8.7 hata"),
      tone: "amber" as const,
      note: t(
        "Even with zero sensors on the heated left half [0, 0.5 m], the heat PDE propagates information backward to estimate the hidden left flux.",
        "Sol yarıda [0, 0.5 m] hiç sensör olmamasına rağmen ısı denklemi bilgiyi geriye taşıyıp gizli sol ısı akısını kestirebilir."
      ),
      showSensorZone: true,
    },
  ];

  const activeChoice = choices.find((c) => c.id === selectedId) ?? choices[0];
  const exp = experiments[selectedId];
  if (!exp) return null;

  const finalIdx = Math.max(0, exp.bundle.binary.snapshots.length - 1);
  const alphaParam = exp.bundle.inverse_params.find((p) => p.name === "alpha");
  const qwParam = exp.bundle.inverse_params.find((p) => p.name === "q_w");

  const toneRing = {
    emerald: "bg-[#34D399]/10 text-[#34D399] ring-1 ring-[#34D399]/50",
    rose: "bg-[#FB7185]/10 text-[#FB7185] ring-1 ring-[#FB7185]/50",
    amber: "bg-[#FBBF24]/10 text-[#FBBF24] ring-1 ring-[#FBBF24]/50",
  };

  return (
    <div className="flex flex-col">
      <div className="mb-7 max-w-2xl">
        <div className="font-mono text-xs tracking-[0.16em] text-[#FF6B2C] uppercase">
          {t("Chapter 09", "Bölüm 09")}
        </div>
        <h1 className="mt-2 text-2xl font-semibold tracking-tight text-zinc-100 sm:text-3xl">
          {t("Why Is It 625× Faster?", "Neden Bu Kadar Hızlı?")}
        </h1>
        <p className="mt-3 text-base leading-relaxed text-zinc-400">
          {t(
            "What took 11.1 hours (3 million Adam steps) in the paper converged in 64 seconds with Fourier scaling + L-BFGS. What happens if we break the rules?",
            "Makalede 11.1 saat (3 milyon adım) süren eğitim, boyutsuzlaştırma + L-BFGS ile 64 saniyeye indi. Peki kuralları bozarsak ne olur?"
          )}
        </p>
      </div>

      {/* 3 Big Comparison Buttons */}
      <div className="mb-7 grid grid-cols-1 gap-3 sm:grid-cols-3">
        {choices.map((c) => {
          const active = c.id === selectedId;
          return (
            <button
              key={c.id}
              onClick={() => setSelectedId(c.id)}
              className={`rounded-lg px-4 py-3.5 text-left transition ${
                active
                  ? toneRing[c.tone]
                  : "bg-white/[0.03] text-zinc-400 ring-1 ring-white/[0.07] hover:bg-white/[0.06] hover:text-zinc-200"
              }`}
            >
              <div className="text-sm font-semibold">{c.title}</div>
              <div className="mt-1 font-mono text-xs tabular-nums opacity-85">
                {c.tag}
              </div>
            </button>
          );
        })}
      </div>

      <EssayPlot1D
        experiment={exp}
        snapshotIndex={finalIdx}
        timeSeconds={2100}
        showSensorZone={activeChoice.showSensorZone}
        caption={t(
          `Time: ${exp.bundle.training.total_wall_sec.toFixed(1)} s · α err: ${
            alphaParam?.relative_error_pct.toFixed(2) ?? "-"
          }% · q_w err: ${qwParam?.relative_error_pct.toFixed(2) ?? "-"}%`,
          `Süre: ${exp.bundle.training.total_wall_sec.toFixed(1)} sn · α hata: %${
            alphaParam?.relative_error_pct.toFixed(2) ?? "-"
          } · q_w hata: %${qwParam?.relative_error_pct.toFixed(2) ?? "-"}`
        )}
      />

      <p className="mt-4 text-sm leading-relaxed text-zinc-400">
        {activeChoice.note}
      </p>

      <div className="flex flex-wrap items-start gap-x-3">
        <CodeToggle
          title={t("View Fourier Scaling & L-BFGS Code", "Fourier Ölçekleme & L-BFGS Kodunu Gör")}
          filename="engine/pinn_lab/core/trainer.py"
          code={LBFGS_CODE}
        />
        <DeepDiveToggle>
          <p>
            <strong className="text-zinc-200">
              {t("The dimensionless Fourier number:", "Boyutsuz Fourier sayısı:")}
            </strong>{" "}
            {t(
              "Substituting x̂ = x/L and t̂ = t/t_max converts ∂T/∂t = α ∂²T/∂x² into ∂T̂/∂t̂ = Fo · ∂²T̂/∂x̂² where Fo = α t_max / L² ≈ 0.355. Both trainable parameters now sit near O(1), eliminating gradient stiffness.",
              "x̂ = x/L ve t̂ = t/t_max dönüşümü ∂T/∂t = α ∂²T/∂x² denklemini ∂T̂/∂t̂ = Fo · ∂²T̂/∂x̂² biçimine sokar (Fo = α t_max / L² ≈ 0.355). İki eğitilebilir parametre de O(1) ölçeğine gelir ve gradyan sertliği ortadan kalkar."
            )}
          </p>
        </DeepDiveToggle>
      </div>
    </div>
  );
}
