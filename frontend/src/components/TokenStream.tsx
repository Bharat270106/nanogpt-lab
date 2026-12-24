import type { TokenItem } from "../types/api";
import { formatTokenLabel } from "../utils/attention";

interface TokenStreamProps {
  tokens: TokenItem[];
  decodedText?: string;
  promptCount: number;
  selectedIdx: number | null;
  onSelectToken: (idx: number) => void;
  isStreaming: boolean;
}

export function TokenStream({
  tokens,
  decodedText,
  promptCount,
  selectedIdx,
  onSelectToken,
  isStreaming,
}: TokenStreamProps) {
  const fullText = decodedText ?? tokens.map((t) => t.text).join("");

  return (
    <section className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
      <div className="flex items-center justify-between mb-3">
        <div>
          <h2 className="text-sm font-semibold text-slate-100">Token-by-Token Stream</h2>
          <p className="text-xs text-slate-400">
            Click any token chip to inspect its causal attention weights &amp; sampling probabilities.
          </p>
        </div>
        <div className="flex items-center gap-3 text-xs text-slate-400">
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-sm bg-indigo-500/40 border border-indigo-400/50" />
            Prompt ({promptCount})
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-sm bg-emerald-500/30 border border-emerald-400/50" />
            Generated ({Math.max(0, tokens.length - promptCount)})
          </span>
        </div>
      </div>

      {tokens.length === 0 ? (
        <div className="rounded-lg border border-dashed border-slate-800 bg-slate-950/60 p-6 text-center text-sm text-slate-500">
          Run generation to stream tokens and inspect causal self-attention.
        </div>
      ) : (
        <div className="space-y-3">
          <div className="flex flex-wrap gap-1.5 max-h-48 overflow-y-auto rounded-lg border border-slate-800/80 bg-slate-950/70 p-3">
            {tokens.map((tok, idx) => {
              const isPrompt = idx < promptCount;
              const isSelected = idx === selectedIdx;
              return (
                <button
                  key={`${idx}-${tok.id}`}
                  type="button"
                  onClick={() => onSelectToken(idx)}
                  title={`pos=${idx} | id=${tok.id} | ${JSON.stringify(tok.text)}`}
                  className={`rounded px-1.5 py-0.5 font-mono text-xs transition border ${
                    isSelected
                      ? "border-amber-400 bg-amber-400/20 text-amber-200 ring-1 ring-amber-400/60"
                      : isPrompt
                        ? "border-indigo-500/40 bg-indigo-500/15 text-indigo-200 hover:border-indigo-400"
                        : "border-emerald-500/35 bg-emerald-500/10 text-emerald-200 hover:border-emerald-400"
                  }`}
                >
                  {formatTokenLabel(tok.text)}
                </button>
              );
            })}
            {isStreaming && (
              <span className="inline-block animate-pulse px-1.5 py-0.5 font-mono text-xs text-cyan-400">
                ▊
              </span>
            )}
          </div>

          <pre className="whitespace-pre-wrap rounded-lg border border-slate-800/70 bg-slate-950/90 p-3 text-sm leading-relaxed text-slate-200 font-serif">
            {fullText}
          </pre>
        </div>
      )}
    </section>
  );
}
