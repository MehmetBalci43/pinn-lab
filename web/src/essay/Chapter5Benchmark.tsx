import { useState } from "react";
import { LoadedExperiment } from "../core/types/experiment";
import { CodeToggle } from "./CodeToggle";
import { EssayPlot1D } from "./EssayPlot1D";

const LBFGS_CODE = `# 1) Boyutsuzlaştırma: Tüm parametreler O(1) ölçeğine çekilir
Fo_init = init_alpha * t_max / (L ** 2)        # ~0.355 (10⁻⁵ yerine!)
q_hat_init = init_q_w * L / (k * T_ref)        # ~1.406 (10⁴ yerine!)
self.p_alpha = nn.Parameter(torch.tensor(Fo_init, dtype=torch.float64))
self.p_qw    = nn.Parameter(torch.tensor(q_hat_init, dtype=torch.float64))

# 2) İki Aşamalı Optimizasyon: Adam (ısınma) -> L-BFGS (hassas kilitlenme)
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

interface CompareChoice {
  id: string;
  title: string;
  tag: string;
  tone: "emerald" | "rose" | "amber";
  note: string;
  showSensorZone?: boolean;
}

const CHOICES: CompareChoice[] = [
  {
    id: "clean_adam_lbfgs",
    title: "Bizim Yöntem",
    tag: "64 sn · %0.10 hata",
    tone: "emerald",
    note: "Fourier boyutsuzlaştırması + Adam + L-BFGS ile makaledeki 11.1 saatlik eğitim 64 saniyede yakınsadı.",
  },
  {
    id: "unnormalized_adam",
    title: "Boyutsuzlaştırma Olmadan",
    tag: "Çöküş · %109 hata",
    tone: "rose",
    note: "Ham birimler (t ∈ [0, 3600], q_w ~ 10⁴) tanh katmanlarını doyurur; ağ kilitlenir ve milyonlarca adım gerekir.",
  },
  {
    id: "sensor_stress_right_half",
    title: "Sadece Sağ Yarıda Sensör",
    tag: "Stres Testi · %8.7 hata",
    tone: "amber",
    note: "Sol yarıda hiç sensör olmamasına rağmen ısı denklemi bilgiyi geriye taşıyıp gizli ısı akısını kestirebilir.",
    showSensorZone: true,
  },
];

/**
 * Bölüm 5: Neden Bu Kadar Hızlı? (Deney Kıyaslaması)
 * 3 large interactive comparison buttons switching ONE clean 1D plot + concise result readout.
 */
export function Chapter5Benchmark({ experiments }: Chapter5Props) {
  const [selectedId, setSelectedId] = useState<string>("clean_adam_lbfgs");

  const activeChoice = CHOICES.find((c) => c.id === selectedId) ?? CHOICES[0];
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
          Bölüm 08
        </div>
        <h1 className="mt-2 text-2xl font-semibold tracking-tight text-zinc-100 sm:text-3xl">
          Neden Bu Kadar Hızlı?
        </h1>
        <p className="mt-3 text-base leading-relaxed text-zinc-400">
          Makalede 11.1 saat (3 milyon adım) süren eğitim, boyutsuzlaştırma +
          L-BFGS ile 64 saniyeye indi. Peki kuralları bozarsak ne olur?
        </p>
      </div>

      {/* 3 Big Comparison Buttons */}
      <div className="mb-7 grid grid-cols-1 gap-3 sm:grid-cols-3">
        {CHOICES.map((c) => {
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

      {/* Single Large 1D Comparison Plot */}
      <EssayPlot1D
        experiment={exp}
        snapshotIndex={finalIdx}
        timeSeconds={2100}
        showSensorZone={activeChoice.showSensorZone}
        caption={`Süre: ${exp.bundle.training.total_wall_sec.toFixed(1)} sn · α hata: %${
          alphaParam?.relative_error_pct.toFixed(2) ?? "-"
        } · q_w hata: %${qwParam?.relative_error_pct.toFixed(2) ?? "-"}`}
      />

      {/* Single-sentence takeaway */}
      <p className="mt-4 text-sm leading-relaxed text-zinc-400">
        {activeChoice.note}
      </p>

      <CodeToggle
        title="Fourier Ölçekleme & L-BFGS PyTorch Kodunu Gör"
        filename="engine/pinn_lab/core/trainer.py"
        code={LBFGS_CODE}
      />
    </div>
  );
}
