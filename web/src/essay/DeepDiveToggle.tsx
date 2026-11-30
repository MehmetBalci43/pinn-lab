import { ReactNode, useState } from "react";
import { BookOpen, ChevronDown, ChevronUp } from "lucide-react";
import { useLang } from "../core/i18n";

interface DeepDiveToggleProps {
  titleEn?: string;
  titleTr?: string;
  children: ReactNode;
}

/**
 * Minimal collapsible "For the Curious / Meraklısına" note drawer.
 * Sits cleanly alongside CodeToggle without cluttering the primary visual stage.
 */
export function DeepDiveToggle({
  titleEn = "For the curious: math & how we solved it",
  titleTr = "Meraklısına: denklemler ve nasıl çözdük?",
  children,
}: DeepDiveToggleProps) {
  const { t } = useLang();
  const [open, setOpen] = useState(false);

  return (
    <div className="mt-3">
      <button
        onClick={() => setOpen((o) => !o)}
        className="inline-flex items-center gap-2 rounded-full border border-white/10 bg-white/[0.03] px-3.5 py-1.5 font-mono text-xs text-zinc-300 transition hover:border-white/25 hover:text-zinc-100"
      >
        <BookOpen className="h-3.5 w-3.5 text-[#22D3EE]" />
        <span>{t(titleEn, titleTr)}</span>
        {open ? (
          <ChevronUp className="h-3.5 w-3.5 text-zinc-500" />
        ) : (
          <ChevronDown className="h-3.5 w-3.5 text-zinc-500" />
        )}
      </button>

      {open && (
        <div className="mt-3 space-y-2.5 rounded-lg border border-white/10 bg-[#0d0d11] p-4 text-xs leading-relaxed text-zinc-400">
          {children}
        </div>
      )}
    </div>
  );
}
