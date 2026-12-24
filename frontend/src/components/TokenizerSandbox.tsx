import { useEffect, useState } from "react";
import { compareTokenizers } from "../api/client";
import type { TokenizeCompareResponse } from "../types/api";
import { formatTokenLabel } from "../utils/attention";

const CHIP_PALETTE = [
  "bg-cyan-500/15 border-cyan-500/35 text-cyan-200",
  "bg-indigo-500/15 border-indigo-500/35 text-indigo-200",
  "bg-emerald-500/15 border-emerald-500/35 text-emerald-200",
  "bg-amber-500/15 border-amber-500/35 text-amber-200",
  "bg-fuchsia-500/15 border-fuchsia-500/35 text-fuchsia-200",
];

const DEFAULT_SAMPLE =
  "Where the mind is without fear and the head is held high;\nInto that heaven of freedom, my Father, let my country awake.";

export function TokenizerSandbox() {
  const [text, setText] = useState(DEFAULT_SAMPLE);
  const [result, setResult] = useState<TokenizeCompareResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    const timer = window.setTimeout(() => {
      compareTokenizers(text)
        .then((res) => {
          if (active) {
            setResult(res);
            setError(null);
          }
        })
        .catch((err: unknown) => {
          if (active) {
            setError(err instanceof Error ? err.message : "Tokenization failed");
          }
        });
    }, 150);
    return () => {
      active = false;
      window.clearTimeout(timer);
    };
  }, [text]);

  return (
    <section className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-sm font-semibold text-slate-100">Live BPE vs. Character Tokenizer Sandbox</h2>
          <p className="text-xs text-slate-400">
            Compare subword merges learned from scratch against character-level splitting on any text.
          </p>
        </div>
        {result && (
          <div className="flex items-center gap-3 font-mono text-xs">
            <span className="rounded bg-indigo-500/15 border border-indigo-500/40 px-2.5 py-1 text-indigo-200">
              Char: {result.char.count} tokens
            </span>
            <span className="rounded bg-cyan-500/15 border border-cyan-500/40 px-2.5 py-1 text-cyan-200">
              BPE: {result.bpe.count} tokens
            </span>
            <span className="rounded bg-emerald-500/15 border border-emerald-500/40 px-2.5 py-1 text-emerald-200">
              Compression: {result.compression_ratio.toFixed(2)}×
            </span>
          </div>
        )}
      </div>

      <textarea
        value={text}
        onChange={(e) => setText(e.target.value)}
        rows={3}
        placeholder="Type or paste poetry, lyrics, or any text to compare tokenizers..."
        className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100 placeholder-slate-500 focus:border-cyan-500 focus:outline-none font-mono"
      />

      {error && (
        <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 p-2.5 text-xs text-rose-200">
          {error}
        </div>
      )}

      {result && (
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
          <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-3">
            <div className="mb-2 flex items-center justify-between text-xs text-slate-300">
              <span className="font-semibold">BPE Subword Tokens (vocab=512)</span>
              <span className="font-mono text-cyan-300">{result.bpe.count} tokens</span>
            </div>
            <div className="flex flex-wrap gap-1 max-h-52 overflow-y-auto">
              {result.bpe.tokens.length === 0 ? (
                <span className="text-xs text-slate-500">Empty input</span>
              ) : (
                result.bpe.tokens.map((tok, idx) => (
                  <span
                    key={`bpe-${idx}`}
                    title={`id=${result.bpe.ids[idx]}`}
                    className={`rounded border px-1.5 py-0.5 font-mono text-xs ${CHIP_PALETTE[idx % CHIP_PALETTE.length]}`}
                  >
                    {formatTokenLabel(tok)}
                  </span>
                ))
              )}
            </div>
          </div>

          <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-3">
            <div className="mb-2 flex items-center justify-between text-xs text-slate-300">
              <span className="font-semibold">Character-Level Tokens</span>
              <span className="font-mono text-indigo-300">{result.char.count} tokens</span>
            </div>
            <div className="flex flex-wrap gap-1 max-h-52 overflow-y-auto">
              {result.char.tokens.length === 0 ? (
                <span className="text-xs text-slate-500">Empty input</span>
              ) : (
                result.char.tokens.map((tok, idx) => (
                  <span
                    key={`char-${idx}`}
                    title={`id=${result.char.ids[idx]}`}
                    className={`rounded border px-1 py-0.5 font-mono text-xs ${CHIP_PALETTE[idx % CHIP_PALETTE.length]}`}
                  >
                    {formatTokenLabel(tok)}
                  </span>
                ))
              )}
            </div>
          </div>
        </div>
      )}
    </section>
  );
}
