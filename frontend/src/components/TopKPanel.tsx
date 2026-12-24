import type { TokenItem, TopKItem } from "../types/api";
import { formatTokenLabel } from "../utils/attention";

interface TopKPanelProps {
  selectedIdx: number | null;
  promptCount: number;
  tokens: TokenItem[];
  stepTopK: TopKItem[][];
}

export function TopKPanel({ selectedIdx, promptCount, tokens, stepTopK }: TopKPanelProps) {
  const genIdx =
    selectedIdx !== null && selectedIdx >= promptCount
      ? selectedIdx - promptCount
      : stepTopK.length > 0
        ? stepTopK.length - 1
        : null;

  const activeTokenIdx = genIdx !== null ? promptCount + genIdx : null;
  const chosenToken = activeTokenIdx !== null ? tokens[activeTokenIdx] : null;
  const candidates = genIdx !== null ? stepTopK[genIdx] ?? [] : [];

  return (
    <section className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
      <div className="mb-3 flex items-center justify-between">
        <div>
          <h2 className="text-sm font-semibold text-slate-100">Next-Token Top-k Distribution</h2>
          <p className="text-xs text-slate-400">
            {selectedIdx !== null && selectedIdx < promptCount
              ? "Prompt tokens are fixed inputs; showing latest generated step."
              : activeTokenIdx !== null
                ? `Sampling distribution for position ${activeTokenIdx}`
                : "Select a generated token to view softmax probabilities."}
          </p>
        </div>
        {chosenToken && (
          <span className="rounded bg-emerald-500/15 border border-emerald-500/40 px-2 py-0.5 font-mono text-xs text-emerald-200">
            sampled: {formatTokenLabel(chosenToken.text)}
          </span>
        )}
      </div>

      {candidates.length === 0 ? (
        <div className="rounded-lg border border-dashed border-slate-800 p-6 text-center text-xs text-slate-500">
          No generated token selected yet.
        </div>
      ) : (
        <div className="space-y-2">
          {candidates.map((cand) => {
            const pct = cand.prob * 100;
            const isChosen = chosenToken?.id === cand.id;
            return (
              <div key={cand.id} className="flex items-center gap-2.5 text-xs">
                <span
                  className={`w-20 truncate rounded px-1.5 py-0.5 font-mono text-center border ${
                    isChosen
                      ? "border-emerald-400 bg-emerald-500/20 text-emerald-200"
                      : "border-slate-800 bg-slate-950 text-slate-300"
                  }`}
                  title={JSON.stringify(cand.text)}
                >
                  {formatTokenLabel(cand.text)}
                </span>
                <div className="flex-1 h-4 rounded bg-slate-950 overflow-hidden border border-slate-800/80">
                  <div
                    className={`h-full transition-all ${
                      isChosen ? "bg-emerald-400/80" : "bg-cyan-500/60"
                    }`}
                    style={{ width: `${Math.max(1.5, pct)}%` }}
                  />
                </div>
                <span className="w-14 text-right font-mono text-slate-300">{pct.toFixed(1)}%</span>
              </div>
            );
          })}
        </div>
      )}
    </section>
  );
}
