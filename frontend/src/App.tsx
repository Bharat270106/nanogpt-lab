import { useEffect, useRef, useState } from "react";
import { fetchHealth, streamGenerate } from "./api/client";
import { AttentionInspector } from "./components/AttentionInspector";
import { BenchmarkDashboard } from "./components/BenchmarkDashboard";
import { ControlsPanel } from "./components/ControlsPanel";
import { TokenStream } from "./components/TokenStream";
import { TokenizerSandbox } from "./components/TokenizerSandbox";
import { TopKPanel } from "./components/TopKPanel";
import type { HealthResponse, ModelKind, TokenItem, TopKItem } from "./types/api";
import {
  type AttentionMatrix,
  appendAttentionRow,
  initAttentionMatrix,
} from "./utils/attention";

type ActiveTab = "playground" | "benchmarks";

export default function App() {
  const [tab, setTab] = useState<ActiveTab>("playground");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);

  const [model, setModel] = useState<ModelKind>("bpe");
  const [prompt, setPrompt] = useState("Where the mind is without fear");
  const [temperature, setTemperature] = useState(0.8);
  const [topK, setTopK] = useState(10);
  const [maxNewTokens, setMaxNewTokens] = useState(48);

  const [tokens, setTokens] = useState<TokenItem[]>([]);
  const [decodedText, setDecodedText] = useState("");
  const [promptCount, setPromptCount] = useState(0);
  const [stepTopK, setStepTopK] = useState<TopKItem[][]>([]);
  const [attention, setAttention] = useState<AttentionMatrix>([]);
  const [selectedIdx, setSelectedIdx] = useState<number | null>(null);
  const [isStreaming, setIsStreaming] = useState(false);
  const [streamError, setStreamError] = useState<string | null>(null);
  const [clampedNotice, setClampedNotice] = useState<string | null>(null);

  const abortRef = useRef<AbortController | null>(null);
  const tokenCountRef = useRef(0);

  useEffect(() => {
    fetchHealth()
      .then((data) => {
        setHealth(data);
        if (!data.models.bpe && data.models.char) setModel("char");
      })
      .catch((err: unknown) => {
        setHealthError(err instanceof Error ? err.message : "Failed to reach FastAPI backend");
      });
  }, []);

  const handleGenerate = async () => {
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    setIsStreaming(true);
    setStreamError(null);
    setClampedNotice(null);
    setTokens([]);
    setDecodedText("");
    setPromptCount(0);
    tokenCountRef.current = 0;
    setStepTopK([]);
    setAttention([]);
    setSelectedIdx(null);

    try {
      await streamGenerate(
        {
          model,
          prompt,
          max_new_tokens: maxNewTokens,
          temperature,
          top_k: topK,
        },
        {
          onPrompt: (evt) => {
            tokenCountRef.current = evt.tokens.length;
            setTokens(evt.tokens);
            setDecodedText(evt.decoded_text ?? evt.tokens.map((t) => t.text).join(""));
            setPromptCount(evt.tokens.length);
            const nLayer = evt.attentions.length;
            const nHead = evt.attentions[0]?.length ?? 0;
            setAttention(initAttentionMatrix(nLayer, nHead, evt.attentions));
            setSelectedIdx(evt.tokens.length - 1);
            if (evt.clamped) {
              setClampedNotice(
                `Clamped max_new_tokens to ${evt.effective_max_new_tokens} to stay within context window.`,
              );
            }
          },
          onToken: (evt) => {
            tokenCountRef.current += 1;
            const nextSelected = tokenCountRef.current - 1;
            setTokens((prev) => [...prev, evt.token]);
            if (evt.decoded_text !== undefined) {
              setDecodedText(evt.decoded_text);
            } else {
              setDecodedText((prev) => prev + evt.token.text);
            }
            setSelectedIdx(nextSelected);
            setStepTopK((prev) => [...prev, evt.top_k]);
            setAttention((prev) => appendAttentionRow(prev, evt.attention_rows));
          },
          onDone: () => {
            if (abortRef.current === controller) {
              setIsStreaming(false);
            }
          },
          onError: (msg) => {
            if (abortRef.current === controller) {
              setStreamError(msg);
              setIsStreaming(false);
            }
          },
        },
        controller.signal,
      );
    } catch (err: unknown) {
      if ((err as Error).name !== "AbortError" && abortRef.current === controller) {
        setStreamError(err instanceof Error ? err.message : "Streaming error");
      }
    } finally {
      if (abortRef.current === controller) {
        setIsStreaming(false);
      }
    }
  };

  const handleStop = () => {
    abortRef.current?.abort();
    setIsStreaming(false);
  };

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      <header className="border-b border-slate-800 bg-slate-950/90 backdrop-blur">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 px-4 py-3">
          <div>
            <h1 className="text-lg font-bold tracking-tight text-white">
              nanoGPT Lab <span className="text-cyan-400">&amp; Attention Inspector</span>
            </h1>
            <p className="text-xs text-slate-400">
              From-scratch PyTorch Transformer + custom BPE trained on public-domain Indian lyrical poetry
            </p>
          </div>

          <div className="flex items-center gap-3">
            {health && (
              <span className="rounded-full border border-emerald-500/30 bg-emerald-500/10 px-2.5 py-1 font-mono text-xs text-emerald-300">
                device: {health.device}
              </span>
            )}
            <nav className="flex rounded-lg border border-slate-800 bg-slate-900 p-0.5 text-xs font-medium">
              <button
                type="button"
                onClick={() => setTab("playground")}
                className={`rounded-md px-3 py-1.5 transition ${
                  tab === "playground" ? "bg-cyan-500 text-slate-950 font-semibold" : "text-slate-300 hover:text-white"
                }`}
              >
                Playground &amp; Attention
              </button>
              <button
                type="button"
                onClick={() => setTab("benchmarks")}
                className={`rounded-md px-3 py-1.5 transition ${
                  tab === "benchmarks" ? "bg-cyan-500 text-slate-950 font-semibold" : "text-slate-300 hover:text-white"
                }`}
              >
                Tokenizer &amp; Benchmarks
              </button>
            </nav>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-7xl px-4 py-6 space-y-5">
        {healthError && (
          <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 p-3 text-sm text-rose-200">
            Backend connection issue: {healthError}
          </div>
        )}
        {streamError && (
          <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 p-3 text-sm text-rose-200">
            {streamError}
          </div>
        )}

        {tab === "playground" ? (
          <div className="space-y-5">
            <ControlsPanel
              health={health}
              model={model}
              onModelChange={setModel}
              prompt={prompt}
              onPromptChange={setPrompt}
              temperature={temperature}
              onTemperatureChange={setTemperature}
              topK={topK}
              onTopKChange={setTopK}
              maxNewTokens={maxNewTokens}
              onMaxNewTokensChange={setMaxNewTokens}
              isStreaming={isStreaming}
              clampedNotice={clampedNotice}
              onGenerate={handleGenerate}
              onStop={handleStop}
            />

            <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
              <div className="lg:col-span-7">
                <TokenStream
                  tokens={tokens}
                  decodedText={decodedText}
                  promptCount={promptCount}
                  selectedIdx={selectedIdx}
                  onSelectToken={setSelectedIdx}
                  isStreaming={isStreaming}
                />
              </div>
              <div className="lg:col-span-5">
                <TopKPanel
                  selectedIdx={selectedIdx}
                  promptCount={promptCount}
                  tokens={tokens}
                  stepTopK={stepTopK}
                />
              </div>
            </div>

            <AttentionInspector
              tokens={tokens}
              attention={attention}
              selectedIdx={selectedIdx}
              onSelectToken={setSelectedIdx}
            />
          </div>
        ) : (
          <div className="space-y-5">
            <TokenizerSandbox />
            <BenchmarkDashboard />
          </div>
        )}
      </main>
    </div>
  );
}
