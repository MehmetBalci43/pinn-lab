import { useMemo } from "react";
import { MathBlock } from "../core/components/MathBlock";
import { useLang } from "../core/i18n";
import { LoadedExperiment } from "../core/types/experiment";
import { DeepDiveToggle } from "./DeepDiveToggle";
import { EssayPlot1D } from "./EssayPlot1D";

interface Chapter2Props {
  noisyExperiment: LoadedExperiment;
}

/**
 * Chapter 02: Real-World Problem (Sparse & Noisy Measurements)
 */
export function Chapter2NoisyProblem({ noisyExperiment }: Chapter2Props) {
  const { t } = useLang();
  const earlyIdx = useMemo(() => {
    const snaps = noisyExperiment.bundle.binary.snapshots;
    let best = 1;
    let bestDiff = Infinity;
    for (let i = 0; i < snaps.length; i++) {
      const diff = Math.abs(snaps[i].step - 100);
      if (diff < bestDiff) {
        bestDiff = diff;
        best = i;
      }
    }
    return best;
  }, [noisyExperiment]);

  const snap = noisyExperiment.bundle.binary.snapshots[earlyIdx];

  return (
    <div className="flex flex-col">
      <div className="mb-8 max-w-2xl">
        <div className="font-mono text-xs tracking-[0.16em] text-[#FF6B2C] uppercase">
          {t("Chapter 02", "Bölüm 02")}
        </div>
        <h1 className="mt-2 text-2xl font-semibold tracking-tight text-zinc-100 sm:text-3xl">
          {t(
            "The Real-World Problem: Sparse & Noisy Data",
            "Gerçek Dünya Problemi: Az ve Gürültülü Veri"
          )}
        </h1>
        <p className="mt-3 text-base leading-relaxed text-zinc-400">
          {t(
            "We don't know how much heat enters from the left",
            "Sol taraftan ne kadar ısı verildiğini"
          )}{" "}
          (<MathBlock latex="q_w" />){" "}
          {t("or the material's thermal diffusivity", "ve malzemenin özelliğini")} (
          <MathBlock latex="\alpha" />).{" "}
          {t(
            "All we have are noisy temperature readings from interior sensors.",
            "Elimizde sadece duvarın içinden alınmış gürültülü sensör ölçümleri var."
          )}
        </p>
      </div>

      <EssayPlot1D
        experiment={noisyExperiment}
        snapshotIndex={earlyIdx}
        timeSeconds={2100}
        caption={t(
          `Untrained network · Step ${snap.step}`,
          `Henüz eğitilmemiş ağ · Adım ${snap.step}`
        )}
      />

      <DeepDiveToggle>
        <p>
          <strong className="text-zinc-200">
            {t("Why synthetic noisy sensors?", "Neden sentetik gürültülü sensörler?")}
          </strong>{" "}
          {t(
            "Following Billah et al. (2023), 2,200 readings (20 fixed interior sensors × 110 timestamps) are sampled from the analytical Green's function and corrupted with 10% Gaussian noise (σ = 0.10 · std(T)). Because we know the ground truth, we can measure exact recovery error.",
            "Billah et al. (2023) makalesini takip ederek analitik Green fonksiyonundan 2.200 ölçüm (20 sabit iç sensör × 110 zaman adımı) alınır ve %10 Gauss gürültüsü (σ = 0.10 · std(T)) eklenir. Gerçek değer bilindiği için ters problem hatası milimetrik ölçülebilir."
          )}
        </p>
      </DeepDiveToggle>
    </div>
  );
}
