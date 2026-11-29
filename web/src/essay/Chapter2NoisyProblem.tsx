import { useMemo } from "react";
import { MathBlock } from "../core/components/MathBlock";
import { LoadedExperiment } from "../core/types/experiment";
import { EssayPlot1D } from "./EssayPlot1D";

interface Chapter2Props {
  noisyExperiment: LoadedExperiment;
}

/**
 * Bölüm 2: Gerçek Dünya Problemi (Az ve Gürültülü Veri)
 * Shows the early (~Step 100) untrained network against 10% noisy sensors & exact truth.
 */
export function Chapter2NoisyProblem({ noisyExperiment }: Chapter2Props) {
  const earlyIdx = useMemo(() => {
    const snaps = noisyExperiment.bundle.binary.snapshots;
    // Find snapshot closest to step ~100 (untrained / very early)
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
          Bölüm 02
        </div>
        <h1 className="mt-2 text-2xl font-semibold tracking-tight text-zinc-100 sm:text-3xl">
          Gerçek Dünya Problemi: Az ve Gürültülü Veri
        </h1>
        <p className="mt-3 text-base leading-relaxed text-zinc-400">
          Sol taraftan ne kadar ısı verildiğini (<MathBlock latex="q_w" />) ve
          malzemenin özelliğini (<MathBlock latex="\alpha" />) bilmiyoruz.
          Elimizde sadece duvarın içinden alınmış gürültülü sensör ölçümleri var.
        </p>
      </div>

      <EssayPlot1D
        experiment={noisyExperiment}
        snapshotIndex={earlyIdx}
        timeSeconds={2100}
        caption={`Henüz eğitilmemiş ağ · Adım ${snap.step}`}
      />
    </div>
  );
}
