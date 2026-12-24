import type { HealthResponse, ModelKind } from "../types/api";

const STARTER_PROMPTS = [
  "Where the mind is without fear",
  "My song has put off her adornments",
  "In the deep shadows of the rainy July",
  "O my heart, the light of the evening",
];

interface ControlsPanelProps {
  health: HealthResponse | null;
  model: ModelKind;
  onModelChange: (model: ModelKind) => void;
  prompt: string;
  onPromptChange: (prompt: string) => void;
  temperature: number;
  onTemperatureChange: (val: number) => void;
  topK: number;
  onTopKChange: (val: number) => void;
  maxNewTokens: number;
  onMaxNewTokensChange: (val: number) => void;
  isStreaming: boolean;
  clampedNotice: string | null;
  onGenerate: () => void;
  onStop: () => void;
}

export function ControlsPanel({
  health,
  model,
  onModelChange,
  prompt,
  onPromptChange,
  temperature,
  onTemperatureChange,
  topK,
  onTopKChange,
  maxNewTokens,
  onMaxNewTokensChange,
  isStreaming,
  clampedNotice,
  onGenerate,
  onStop,
}: ControlsPanelProps) {
  const activeInfo = health?.models[model] ?? null;

  return (
    <section className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 shadow-sm">
      <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
        <div className="flex items-center gap-2">
          {(["bpe", "char"] as const).map((kind) => {
            const info = health?.models[kind];
            const selected = model === kind;
            return (
              <button
                key={kind}
                type="button"
                disabled={isStreaming}
                onClick={() => onModelChange(kind)}
                className={`rounded-lg border px-3 py-1.5 text-sm font-medium transition ${
                  selected
                    ? "border-cyan-500 bg-cyan-500/15 text-cyan-200"
                    : "border-slate-700 bg-slate-950/60 text-slate-300 hover:border-slate-600"
                } disabled:opacity-50`}
              >
                <span>{kind === "bpe" ? "BPE-GPT" : "Char-GPT"}</span>
                {info && (
                  <span className="ml-2 text-xs text-slate-400">
                    v={info.vocab_size} · {(info.param_count / 1000).toFixed(0)}k
                  </span>
                )}
              </button>
            );
          })}
        </div>

        {activeInfo && (
          <div className="text-xs text-slate-400 font-mono">
            {activeInfo.n_layer}L · {activeInfo.n_head}H · d={activeInfo.n_embd} · ctx={activeInfo.block_size}
          </div>
        )}
      </div>

      <div className="mb-3 flex flex-wrap gap-1.5">
        {STARTER_PROMPTS.map((preset) => (
          <button
            key={preset}
            type="button"
            disabled={isStreaming}
            onClick={() => onPromptChange(preset)}
            className="rounded-full border border-slate-700/80 bg-slate-950/70 px-2.5 py-1 text-xs text-slate-300 hover:border-cyan-500/50 hover:text-cyan-200 transition disabled:opacity-50"
          >
            {preset}
          </button>
        ))}
      </div>

      <textarea
        value={prompt}
        onChange={(e) => onPromptChange(e.target.value)}
        disabled={isStreaming}
        rows={2}
        placeholder="Enter a poetic prompt..."
        className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100 placeholder-slate-500 focus:border-cyan-500 focus:outline-none font-mono"
      />

      <div className="mt-4 grid grid-cols-1 gap-4 sm:grid-cols-3">
        <label className="block">
          <div className="flex justify-between text-xs text-slate-300 mb-1">
            <span>Temperature</span>
            <span className="font-mono text-cyan-300">{temperature.toFixed(2)}</span>
          </div>
          <input
            type="range"
            min={0.1}
            max={2.0}
            step={0.05}
            value={temperature}
            disabled={isStreaming}
            onChange={(e) => onTemperatureChange(parseFloat(e.target.value))}
            className="w-full accent-cyan-400"
          />
        </label>

        <label className="block">
          <div className="flex justify-between text-xs text-slate-300 mb-1">
            <span>Top-k Sampling</span>
            <span className="font-mono text-cyan-300">{topK}</span>
          </div>
          <input
            type="range"
            min={1}
            max={40}
            step={1}
            value={topK}
            disabled={isStreaming}
            onChange={(e) => onTopKChange(parseInt(e.target.value, 10))}
            className="w-full accent-cyan-400"
          />
        </label>

        <label className="block">
          <div className="flex justify-between text-xs text-slate-300 mb-1">
            <span>Max New Tokens</span>
            <span className="font-mono text-cyan-300">{maxNewTokens}</span>
          </div>
          <input
            type="range"
            min={16}
            max={120}
            step={4}
            value={maxNewTokens}
            disabled={isStreaming}
            onChange={(e) => onMaxNewTokensChange(parseInt(e.target.value, 10))}
            className="w-full accent-cyan-400"
          />
        </label>
      </div>

      <div className="mt-4 flex flex-wrap items-center justify-between gap-3">
        <div className="text-xs text-amber-300/90">{clampedNotice ?? ""}</div>
        <div className="flex gap-2">
          {isStreaming ? (
            <button
              type="button"
              onClick={onStop}
              className="rounded-lg bg-rose-600 px-4 py-2 text-sm font-medium text-white hover:bg-rose-500 transition"
            >
              Stop Stream
            </button>
          ) : (
            <button
              type="button"
              onClick={onGenerate}
              disabled={!prompt.trim() || !activeInfo}
              className="rounded-lg bg-cyan-500 px-4 py-2 text-sm font-semibold text-slate-950 hover:bg-cyan-400 transition disabled:opacity-40"
            >
              Generate &amp; Inspect
            </button>
          )}
        </div>
      </div>
    </section>
  );
}
