import { useEffect, useRef, useState } from "react";
import { MathBlock } from "../core/components/MathBlock";
import { useLang } from "../core/i18n";
import { CodeToggle } from "./CodeToggle";
import { DeepDiveToggle } from "./DeepDiveToggle";

interface ChapterMLPProps {
  isActive: boolean;
}

const MLP_CODE = `class MLP(nn.Module):
    def __init__(self, layer_sizes=[2, 20, 20, 20, 20, 1]):
        super().__init__()
        layers = []
        for i in range(len(layer_sizes) - 1):
            lin = nn.Linear(layer_sizes[i], layer_sizes[i + 1])
            nn.init.xavier_normal_(lin.weight)  # Dengeli gradyan akışı
            nn.init.zeros_(lin.bias)
            layers.append(lin)
            if i < len(layer_sizes) - 2:
                layers.append(nn.Tanh())        # 2. türevi (d²T/dx²) sıfır olmaz!
        self.net = nn.Sequential(*layers)

    def forward(self, x_hat, t_hat):
        return self.net(torch.cat([x_hat, t_hat], dim=1))  # Çıktı: T̂(x, t)`;

/**
 * Bölüm 03: Sinir Ağı Mimarisi & İleri Geçiş (Animated 3Blue1Brown-style MLP)
 * Animates glowing signal pulses traveling from normalized inputs (x̂, t̂) through
 * tanh hidden layers to T̂(x, t), with an interactive toggle comparing Tanh vs ReLU 2nd derivative.
 */
export function ChapterMLP({ isActive }: ChapterMLPProps) {
  const { t, lang } = useLang();
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const isActiveRef = useRef(isActive);
  isActiveRef.current = isActive;
  const langRef = useRef(lang);
  langRef.current = lang;

  const [activation, setActivation] = useState<"tanh" | "relu">("tanh");
  const actRef = useRef(activation);
  actRef.current = activation;

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    // Visual topology: 2 inputs -> 5 -> 5 -> 5 -> 1 output (representative of 2->20x4->1)
    const layers = [2, 5, 5, 5, 1];
    let animId = 0;
    let t = 0;
    let last = performance.now();

    const draw = (now: number) => {
      const dt = Math.min(0.05, (now - last) / 1000);
      last = now;

      if (!isActiveRef.current) {
        animId = requestAnimationFrame(draw);
        return;
      }

      const w = canvas.clientWidth;
      const h = canvas.clientHeight;
      if (w <= 0 || h <= 0) {
        animId = requestAnimationFrame(draw);
        return;
      }

      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      if (canvas.width !== Math.floor(w * dpr) || canvas.height !== Math.floor(h * dpr)) {
        canvas.width = Math.floor(w * dpr);
        canvas.height = Math.floor(h * dpr);
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      }

      t += dt * 0.55;
      const cycle = t % 1; // 0 -> 1 pulse traveling left-to-right across all 4 transitions
      const isTanh = actRef.current === "tanh";

      ctx.fillStyle = "#09090b";
      ctx.fillRect(0, 0, w, h);

      const padX = Math.max(76, w * 0.11);
      const padY = 36;
      const usableW = w - padX * 2;
      const usableH = h - padY * 2 - 24;

      // Compute node coordinates
      const coords: { x: number; y: number }[][] = layers.map((count, li) => {
        const x = padX + (li / (layers.length - 1)) * usableW;
        return Array.from({ length: count }, (_, ni) => {
          const frac = count === 1 ? 0.5 : ni / (count - 1);
          const y = padY + frac * usableH;
          return { x, y };
        });
      });

      const numSegs = layers.length - 1;
      const activeSegFloat = cycle * numSegs;
      const activeSeg = Math.floor(activeSegFloat);
      const segProgress = activeSegFloat - activeSeg;

      // Draw connections + animated signal pulses
      for (let li = 0; li < numSegs; li++) {
        const fromLayer = coords[li];
        const toLayer = coords[li + 1];

        for (let i = 0; i < fromLayer.length; i++) {
          for (let j = 0; j < toLayer.length; j++) {
            const a = fromLayer[i];
            const b = toLayer[j];

            const isCurrent = li === activeSeg;
            ctx.strokeStyle = isCurrent
              ? isTanh
                ? "rgba(255, 107, 44, 0.28)"
                : "rgba(251, 113, 133, 0.25)"
              : "rgba(255, 255, 255, 0.065)";
            ctx.lineWidth = isCurrent ? 1.25 : 0.8;
            ctx.beginPath();
            ctx.moveTo(a.x, a.y);
            ctx.lineTo(b.x, b.y);
            ctx.stroke();

            // Glowing signal particle traveling along active layer edges
            if (isCurrent && (i + j) % 2 === 0) {
              const px = a.x + (b.x - a.x) * segProgress;
              const py = a.y + (b.y - a.y) * segProgress;
              ctx.fillStyle = isTanh ? "#FFF7CC" : "#FB7185";
              ctx.beginPath();
              ctx.arc(px, py, 2.3, 0, Math.PI * 2);
              ctx.fill();
            }
          }
        }
      }

      // Draw neurons
      coords.forEach((layer, li) => {
        const isInput = li === 0;
        const isOutput = li === layers.length - 1;
        const glowAmt = Math.max(0, 1 - Math.abs(activeSegFloat - li));

        layer.forEach((pt, ni) => {
          const r = isInput || isOutput ? 15 : 10;

          if (glowAmt > 0.05) {
            const halo = ctx.createRadialGradient(pt.x, pt.y, 2, pt.x, pt.y, r * 2.4);
            const col = isInput
              ? `rgba(34, 211, 238, ${0.35 * glowAmt})`
              : isTanh
                ? `rgba(255, 107, 44, ${0.4 * glowAmt})`
                : `rgba(251, 113, 133, ${0.4 * glowAmt})`;
            halo.addColorStop(0, col);
            halo.addColorStop(1, "rgba(9, 9, 11, 0)");
            ctx.fillStyle = halo;
            ctx.beginPath();
            ctx.arc(pt.x, pt.y, r * 2.4, 0, Math.PI * 2);
            ctx.fill();
          }

          ctx.fillStyle = "#121217";
          ctx.strokeStyle = isInput
            ? "#22D3EE"
            : isOutput
              ? "#FF6B2C"
              : isTanh
                ? `rgba(255, 181, 154, ${0.35 + 0.6 * glowAmt})`
                : `rgba(251, 113, 133, ${0.35 + 0.6 * glowAmt})`;
          ctx.lineWidth = isInput || isOutput ? 2 : 1.5;
          ctx.beginPath();
          ctx.arc(pt.x, pt.y, r, 0, Math.PI * 2);
          ctx.fill();
          ctx.stroke();

          // Labels inside input/output nodes
          ctx.font = '600 11px "JetBrains Mono", monospace';
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          if (isInput) {
            ctx.fillStyle = "#E0FAFF";
            ctx.fillText(ni === 0 ? "x̂" : "t̂", pt.x, pt.y + 0.5);
          } else if (isOutput) {
            ctx.fillStyle = "#FFF7CC";
            ctx.fillText("T̂", pt.x, pt.y + 0.5);
          } else {
            ctx.fillStyle = "rgba(255,255,255,0.45)";
            ctx.font = '400 9px "JetBrains Mono", monospace';
            ctx.fillText("σ", pt.x, pt.y + 0.5);
          }
        });
      });

      // Bottom layer captions
      ctx.textBaseline = "alphabetic";
      ctx.font = '500 10.5px "JetBrains Mono", monospace';
      ctx.textAlign = "center";
      const captions =
        langRef.current === "en"
          ? ["Input [0,1]", "Hidden 1 (20)", "Hidden 2 (20)", "Hidden 3-4 (20)", "Output T̂(x,t)"]
          : ["Girdi [0,1]", "Gizli 1 (20)", "Gizli 2 (20)", "Gizli 3-4 (20)", "Çıktı T̂(x,t)"];
      coords.forEach((layer, li) => {
        ctx.fillStyle = li === 0 ? "#22D3EE" : li === layers.length - 1 ? "#FF6B2C" : "#71717a";
        ctx.fillText(captions[li], layer[0].x, h - 10);
      });

      animId = requestAnimationFrame(draw);
    };

    animId = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(animId);
  }, []);

  return (
    <div className="flex flex-col">
      <div className="mb-6 max-w-2xl">
        <div className="font-mono text-xs tracking-[0.16em] text-[#FF6B2C] uppercase">
          {t("Chapter 03", "Bölüm 03")}
        </div>
        <h1 className="mt-2 text-2xl font-semibold tracking-tight text-zinc-100 sm:text-3xl">
          {t("Neural Network Architecture & Forward Pass", "Sinir Ağı Mimarisi & İleri Geçiş")}
        </h1>
        <p className="mt-3 text-base leading-relaxed text-zinc-400">
          {t("The network maps normalized space-time coordinates", "Ağ, normalize edilmiş konum ve zamanı")} (
          <MathBlock latex="\hat{x}, \hat{t} \in [0,1]" />)
          {t(
            " through 4 hidden layers to predict temperature",
            " alır, 4 gizli katmandan geçirip o noktadaki sıcaklığı"
          )}{" "}
          (<MathBlock latex="\hat{T}" />).{" "}
          {t("Every neuron uses smooth", "Her nöron pürüzsüz")}{" "}
          <MathBlock latex="\tanh" /> {t("activations.", "aktivasyonu kullanır.")}
        </p>
      </div>

      {/* Animated Neural Network Canvas */}
      <canvas ref={canvasRef} className="h-[270px] w-full" />

      {/* Minimal Tanh vs ReLU interactive explanation */}
      <div className="mt-5 flex flex-wrap items-center justify-between gap-4 border-t border-white/[0.08] pt-5">
        <div className="flex items-center gap-2 font-mono text-xs">
          <button
            onClick={() => setActivation("tanh")}
            className={`rounded-full px-3.5 py-1.5 transition ${
              activation === "tanh"
                ? "bg-[#FF6B2C]/15 text-[#FF6B2C] ring-1 ring-[#FF6B2C]/50"
                : "text-zinc-500 hover:text-zinc-300"
            }`}
          >
            {t("σ = tanh (Used)", "σ = tanh (Kullanılan)")}
          </button>
          <button
            onClick={() => setActivation("relu")}
            className={`rounded-full px-3.5 py-1.5 transition ${
              activation === "relu"
                ? "bg-rose-500/15 text-rose-400 ring-1 ring-rose-500/50"
                : "text-zinc-500 hover:text-zinc-300"
            }`}
          >
            {t("σ = ReLU (Why not?)", "σ = ReLU (Neden olmaz?)")}
          </button>
        </div>

        <p className="max-w-lg text-xs leading-relaxed text-zinc-400">
          {activation === "tanh" ? (
            <>
              <strong className="text-zinc-200">
                {t("Tanh is infinitely differentiable:", "Tanh sonsuz kez türevlenebilir:")}
              </strong>{" "}
              {t("The heat equation's second derivative", "Isı denklemindeki")}{" "}
              <MathBlock latex="\partial^2 \hat{T} / \partial x^2" />{" "}
              {t("stays smooth and non-zero everywhere.", "ikinci türevi her noktada pürüzsüz ve sıfırdan farklı kalır.")}
            </>
          ) : (
            <>
              <strong className="text-rose-400">
                {t("ReLU is piecewise linear:", "ReLU parçalı doğrusaldır:")}
              </strong>{" "}
              {t("Its second derivative", "İkinci türevi")}{" "}
              <MathBlock latex="\text{ReLU}''(z) = 0" />{" "}
              {t(
                "vanishes identically, blinding the heat equation residual.",
                "olduğu için ısı denklemi kalıntısı tamamen körleşir ve ağ fiziği öğrenemez."
              )}
            </>
          )}
        </p>
      </div>

      <div className="flex flex-wrap items-start gap-x-3">
        <CodeToggle
          title={t("View PyTorch MLP Code", "PyTorch MLP Kodunu Gör")}
          filename="engine/pinn_lab/core/network.py"
          code={MLP_CODE}
        />
        <DeepDiveToggle>
          <p>
            <strong className="text-zinc-200">
              {t("Weight initialization & scaling:", "Ağırlık başlangıcı ve ölçekleme:")}
            </strong>{" "}
            {t(
              "Weights use Glorot/Xavier normal initialization so tanh neurons start in their linear, unsaturated regime. Feeding raw time t ∈ [0, 3600] immediately saturates tanh(z) ≈ ±1 where gradients vanish; scaling inputs to [0, 1] prevents saturation.",
              "Ağırlıklar Xavier normal dağılımıyla başlatılır ki tanh nöronları doyuma ulaşmadan doğrusal bölgede başlasın. Ham t ∈ [0, 3600] girdisi tanh(z) ≈ ±1'de anında doyuma girip gradyanı öldürür; [0, 1] ölçeklemesi bunu önler."
            )}
          </p>
        </DeepDiveToggle>
      </div>
    </div>
  );
}
