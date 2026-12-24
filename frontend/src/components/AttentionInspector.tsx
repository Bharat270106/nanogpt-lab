import { useEffect, useRef, useState } from "react";
import type { TokenItem } from "../types/api";
import { type AttentionMatrix, formatTokenLabel } from "../utils/attention";

interface AttentionInspectorProps {
  tokens: TokenItem[];
  attention: AttentionMatrix;
  selectedIdx: number | null;
  onSelectToken: (idx: number) => void;
}

interface HoverCell {
  queryIdx: number;
  keyIdx: number;
  weight: number;
}

function drawAttentionCanvas(
  canvas: HTMLCanvasElement,
  headMatrix: number[][],
  activeQueryIdx: number | null,
  sizePx: number,
) {
  const n = headMatrix.length;
  canvas.width = sizePx;
  canvas.height = sizePx;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  ctx.fillStyle = "#020617";
  ctx.fillRect(0, 0, sizePx, sizePx);
  if (n === 0) return;

  const cell = sizePx / n;
  for (let r = 0; r < n; r++) {
    const row = headMatrix[r] ?? [];
    for (let c = 0; c < n; c++) {
      if (c > r) {
        // Masked future position (causal upper triangle)
        ctx.fillStyle = "#0b1222";
      } else {
        const w = row[c] ?? 0;
        const alpha = Math.min(1, Math.pow(w, 0.65));
        ctx.fillStyle = `rgba(34, 211, 238, ${0.06 + alpha * 0.94})`;
      }
      ctx.fillRect(c * cell, r * cell, Math.ceil(cell), Math.ceil(cell));
    }
  }

  if (activeQueryIdx !== null && activeQueryIdx >= 0 && activeQueryIdx < n) {
    ctx.strokeStyle = "#fbbf24";
    ctx.lineWidth = Math.max(1, Math.min(2, cell * 0.2));
    ctx.strokeRect(0, activeQueryIdx * cell, (activeQueryIdx + 1) * cell, cell);
  }
}

export function AttentionInspector({
  tokens,
  attention,
  selectedIdx,
  onSelectToken,
}: AttentionInspectorProps) {
  const nLayer = attention.length;
  const nHead = attention[0]?.length ?? 0;
  const seqLen = tokens.length;

  const [layer, setLayer] = useState(0);
  const [head, setHead] = useState(0);
  const [hoverCell, setHoverCell] = useState<HoverCell | null>(null);

  const safeLayer = Math.min(layer, Math.max(0, nLayer - 1));
  const safeHead = Math.min(head, Math.max(0, nHead - 1));
  const queryIdx = selectedIdx !== null && selectedIdx < seqLen ? selectedIdx : seqLen > 0 ? seqLen - 1 : null;

  const mainCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const miniCanvasRefs = useRef<(HTMLCanvasElement | null)[]>([]);

  const activeHeadMatrix = attention[safeLayer]?.[safeHead] ?? [];
  const activeRowWeights = queryIdx !== null ? activeHeadMatrix[queryIdx] ?? [] : [];

  useEffect(() => {
    if (mainCanvasRef.current) {
      drawAttentionCanvas(mainCanvasRef.current, activeHeadMatrix, queryIdx, 360);
    }
  }, [activeHeadMatrix, queryIdx]);

  useEffect(() => {
    const layerHeads = attention[safeLayer] ?? [];
    layerHeads.forEach((headMat, hIdx) => {
      const el = miniCanvasRefs.current[hIdx];
      if (el) drawAttentionCanvas(el, headMat, queryIdx, 96);
    });
  }, [attention, safeLayer, queryIdx]);

  const handleCanvasMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (seqLen === 0 || !mainCanvasRef.current) return;
    const rect = mainCanvasRef.current.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;
    const c = Math.min(seqLen - 1, Math.max(0, Math.floor((x / rect.width) * seqLen)));
    const r = Math.min(seqLen - 1, Math.max(0, Math.floor((y / rect.height) * seqLen)));
    if (c > r) {
      setHoverCell(null);
      return;
    }
    const w = activeHeadMatrix[r]?.[c] ?? 0;
    setHoverCell({ queryIdx: r, keyIdx: c, weight: w });
  };

  const handleCanvasClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (seqLen === 0 || !mainCanvasRef.current) return;
    const rect = mainCanvasRef.current.getBoundingClientRect();
    const y = e.clientY - rect.top;
    const r = Math.min(seqLen - 1, Math.max(0, Math.floor((y / rect.height) * seqLen)));
    onSelectToken(r);
  };

  if (nLayer === 0 || seqLen === 0) {
    return (
      <section className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
        <h2 className="text-sm font-semibold text-slate-100 mb-2">Causal Self-Attention Inspector</h2>
        <div className="rounded-lg border border-dashed border-slate-800 p-8 text-center text-xs text-slate-500">
          Generate tokens to inspect causal attention heatmaps across layers and heads.
        </div>
      </section>
    );
  }

  return (
    <section className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-sm font-semibold text-slate-100">Causal Self-Attention Inspector</h2>
          <p className="text-xs text-slate-400">
            Lower-triangular causal weights: row i attends strictly to keys 0..i.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <div className="flex items-center gap-1">
            <span className="text-xs text-slate-400 mr-1">Layer</span>
            {Array.from({ length: nLayer }, (_, l) => (
              <button
                key={l}
                type="button"
                onClick={() => setLayer(l)}
                className={`rounded px-2 py-1 font-mono text-xs border transition ${
                  safeLayer === l
                    ? "border-cyan-400 bg-cyan-500/20 text-cyan-200"
                    : "border-slate-700 bg-slate-950 text-slate-400 hover:text-slate-200"
                }`}
              >
                L{l}
              </button>
            ))}
          </div>

          <div className="flex items-center gap-1">
            <span className="text-xs text-slate-400 mr-1">Head</span>
            {Array.from({ length: nHead }, (_, h) => (
              <button
                key={h}
                type="button"
                onClick={() => setHead(h)}
                className={`rounded px-2 py-1 font-mono text-xs border transition ${
                  safeHead === h
                    ? "border-amber-400 bg-amber-500/20 text-amber-200"
                    : "border-slate-700 bg-slate-950 text-slate-400 hover:text-slate-200"
                }`}
              >
                H{h}
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* Token-highlight overlay for the active query row */}
      <div className="rounded-lg border border-slate-800 bg-slate-950/80 p-3">
        <div className="mb-2 flex items-center justify-between text-xs text-slate-400">
          <span>
            Attention from Query{" "}
            <span className="font-mono text-amber-300">
              [{queryIdx}] &ldquo;{queryIdx !== null ? formatTokenLabel(tokens[queryIdx].text) : ""}&rdquo;
            </span>{" "}
            (L{safeLayer} · H{safeHead})
          </span>
          <span className="font-mono text-slate-500">brighter = higher weight</span>
        </div>
        <div className="flex flex-wrap gap-1">
          {tokens.slice(0, (queryIdx ?? -1) + 1).map((tok, kIdx) => {
            const w = activeRowWeights[kIdx] ?? 0;
            return (
              <span
                key={`key-${kIdx}`}
                title={`Key[${kIdx}] ${JSON.stringify(tok.text)} weight=${w.toFixed(4)}`}
                style={{
                  backgroundColor: `rgba(34, 211, 238, ${0.07 + Math.min(0.85, w * 1.4)})`,
                }}
                className="rounded border border-slate-700/70 px-1.5 py-0.5 font-mono text-xs text-slate-100"
              >
                {formatTokenLabel(tok.text)}
                <span className="ml-1 text-[10px] text-slate-300/80">{(w * 100).toFixed(0)}%</span>
              </span>
            );
          })}
        </div>
      </div>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
        {/* Main T x T causal heatmap */}
        <div className="lg:col-span-7 flex flex-col items-center rounded-lg border border-slate-800 bg-slate-950/70 p-3">
          <div className="mb-2 flex w-full items-center justify-between text-xs text-slate-400">
            <span>T × T Causal Matrix ({seqLen} × {seqLen})</span>
            <span className="font-mono text-cyan-300">
              {hoverCell
                ? `Q[${hoverCell.queryIdx}] "${formatTokenLabel(tokens[hoverCell.queryIdx].text)}" → K[${hoverCell.keyIdx}] "${formatTokenLabel(tokens[hoverCell.keyIdx].text)}": ${hoverCell.weight.toFixed(3)}`
                : "Hover cells or click row to select query"}
            </span>
          </div>
          <canvas
            ref={mainCanvasRef}
            onMouseMove={handleCanvasMove}
            onMouseLeave={() => setHoverCell(null)}
            onClick={handleCanvasClick}
            className="w-full max-w-[360px] aspect-square cursor-crosshair rounded border border-slate-800"
          />
        </div>

        {/* All heads mini-grid for selected layer */}
        <div className="lg:col-span-5 rounded-lg border border-slate-800 bg-slate-950/70 p-3">
          <div className="mb-2 text-xs text-slate-400">
            Layer {safeLayer} — All Heads Overview (click to focus)
          </div>
          <div className="grid grid-cols-2 gap-3">
            {Array.from({ length: nHead }, (_, hIdx) => (
              <button
                key={hIdx}
                type="button"
                onClick={() => setHead(hIdx)}
                className={`flex flex-col items-center rounded-lg border p-2 transition ${
                  safeHead === hIdx
                    ? "border-amber-400 bg-amber-500/10"
                    : "border-slate-800 bg-slate-900/60 hover:border-slate-600"
                }`}
              >
                <span className="mb-1.5 font-mono text-xs text-slate-300">Head {hIdx}</span>
                <canvas
                  ref={(el) => {
                    miniCanvasRefs.current[hIdx] = el;
                  }}
                  className="w-24 h-24 rounded border border-slate-800"
                />
              </button>
            ))}
          </div>
        </div>
      </div>
    </section>
  );
}
