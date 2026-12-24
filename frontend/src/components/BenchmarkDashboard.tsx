import { useEffect, useState } from "react";
import { fetchBenchmarks } from "../api/client";
import type { BenchmarksResponse } from "../types/api";

interface SeriesSpec {
  label: string;
  color: string;
  dashed?: boolean;
  points: { x: number; y: number }[];
}

function SvgLineChart({
  title,
  subtitle,
  series,
  yLabel,
}: {
  title: string;
  subtitle: string;
  series: SeriesSpec[];
  yLabel: string;
}) {
  const width = 520;
  const height = 230;
  const pad = { top: 18, right: 18, bottom: 32, left: 48 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const allPts = series.flatMap((s) => s.points);
  const maxX = Math.max(1, ...allPts.map((p) => p.x));
  const minYRaw = allPts.length > 0 ? Math.min(...allPts.map((p) => p.y)) : 0;
  const maxYRaw = allPts.length > 0 ? Math.max(...allPts.map((p) => p.y)) : 1;
  const minY = Math.max(0, minYRaw * 0.92);
  const maxY = maxYRaw * 1.05 || 1;

  const mapX = (x: number) => pad.left + (x / maxX) * plotW;
  const mapY = (y: number) => pad.top + plotH - ((y - minY) / Math.max(1e-6, maxY - minY)) * plotH;

  const yTicks = [0, 0.25, 0.5, 0.75, 1].map((t) => minY + t * (maxY - minY));
  const xTicks = [0, 0.25, 0.5, 0.75, 1].map((t) => Math.round(t * maxX));

  return (
    <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-3">
      <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
        <div>
          <h3 className="text-xs font-semibold text-slate-100">{title}</h3>
          <p className="text-[11px] text-slate-400">{subtitle}</p>
        </div>
        <div className="flex flex-wrap gap-3 text-[11px]">
          {series.map((s) => (
            <span key={s.label} className="inline-flex items-center gap-1.5 text-slate-300">
              <span
                className="inline-block h-0.5 w-4"
                style={{
                  backgroundColor: s.color,
                  borderTop: s.dashed ? `2px dashed ${s.color}` : undefined,
                }}
              />
              {s.label}
            </span>
          ))}
        </div>
      </div>

      <svg viewBox={`0 0 ${width} ${height}`} className="w-full h-auto">
        {yTicks.map((tick, idx) => {
          const y = mapY(tick);
          return (
            <g key={`y-${idx}`}>
              <line x1={pad.left} y1={y} x2={width - pad.right} y2={y} stroke="#1e293b" strokeWidth={1} />
              <text x={pad.left - 6} y={y + 3} textAnchor="end" fontSize={10} fill="#94a3b8">
                {tick.toFixed(2)}
              </text>
            </g>
          );
        })}
        {xTicks.map((tick, idx) => {
          const x = mapX(tick);
          return (
            <text key={`x-${idx}`} x={x} y={height - 10} textAnchor="middle" fontSize={10} fill="#94a3b8">
              {tick}
            </text>
          );
        })}
        <text
          x={12}
          y={pad.top + plotH / 2}
          textAnchor="middle"
          fontSize={10}
          fill="#64748b"
          transform={`rotate(-90 12 ${pad.top + plotH / 2})`}
        >
          {yLabel}
        </text>
        {series.map((s) => {
          if (s.points.length === 0) return null;
          const d = s.points
            .map((pt, i) => `${i === 0 ? "M" : "L"}${mapX(pt.x).toFixed(1)},${mapY(pt.y).toFixed(1)}`)
            .join(" ");
          return (
            <path
              key={s.label}
              d={d}
              fill="none"
              stroke={s.color}
              strokeWidth={2}
              strokeDasharray={s.dashed ? "5 4" : undefined}
            />
          );
        })}
      </svg>
    </div>
  );
}

export function BenchmarkDashboard() {
  const [data, setData] = useState<BenchmarksResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    fetchBenchmarks()
      .then(setData)
      .catch((err: unknown) => setError(err instanceof Error ? err.message : "Failed to load benchmarks"));
  }, []);

  if (error) {
    return (
      <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 p-4 text-sm text-rose-200">
        {error}
      </div>
    );
  }
  if (!data) {
    return (
      <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-6 text-sm text-slate-400">
        Loading training benchmarks...
      </div>
    );
  }

  const charModel = data.models.char;
  const bpeModel = data.models.bpe;

  const lossSeries: SeriesSpec[] = [
    ...(charModel
      ? [
          {
            label: "Char Val Loss",
            color: "#818cf8",
            points: charModel.history.map((h) => ({ x: h.step, y: h.val_loss })),
          },
          {
            label: "Char Train Loss",
            color: "#818cf8",
            dashed: true,
            points: charModel.history.map((h) => ({ x: h.step, y: h.train_loss })),
          },
        ]
      : []),
    ...(bpeModel
      ? [
          {
            label: "BPE Val Loss",
            color: "#22d3ee",
            points: bpeModel.history.map((h) => ({ x: h.step, y: h.val_loss })),
          },
          {
            label: "BPE Train Loss",
            color: "#22d3ee",
            dashed: true,
            points: bpeModel.history.map((h) => ({ x: h.step, y: h.train_loss })),
          },
        ]
      : []),
  ];

  const bpcSeries: SeriesSpec[] = [
    ...(charModel
      ? [
          {
            label: "Char Val BPC",
            color: "#818cf8",
            points: charModel.history.map((h) => ({ x: h.step, y: h.val_bpc })),
          },
        ]
      : []),
    ...(bpeModel
      ? [
          {
            label: "BPE Val BPC",
            color: "#34d399",
            points: bpeModel.history.map((h) => ({ x: h.step, y: h.val_bpc })),
          },
        ]
      : []),
  ];

  const rows = [
    { label: "Vocab Size", char: charModel?.vocab_size, bpe: bpeModel?.vocab_size },
    { label: "Parameters", char: charModel?.param_count.toLocaleString(), bpe: bpeModel?.param_count.toLocaleString() },
    { label: "Total Corpus Tokens", char: charModel?.total_tokens.toLocaleString(), bpe: bpeModel?.total_tokens.toLocaleString() },
    { label: "Compression Ratio", char: charModel ? `${charModel.compression_ratio.toFixed(2)}×` : "—", bpe: bpeModel ? `${bpeModel.compression_ratio.toFixed(2)}×` : "—" },
    { label: "Final Val Loss (nats/tok)", char: charModel?.final_val_loss.toFixed(4), bpe: bpeModel?.final_val_loss.toFixed(4) },
    { label: "Token Perplexity", char: charModel?.final_val_ppl.toFixed(2), bpe: bpeModel?.final_val_ppl.toFixed(2) },
    { label: "Normalized Bits-Per-Char (BPC)", char: charModel?.final_val_bpc.toFixed(4), bpe: bpeModel?.final_val_bpc.toFixed(4) },
    { label: "Training Throughput (tok/s)", char: charModel?.tokens_per_sec.toLocaleString(), bpe: bpeModel?.tokens_per_sec.toLocaleString() },
  ];

  return (
    <section className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="text-sm font-semibold text-slate-100">Char-GPT vs. BPE-GPT Training Benchmarks</h2>
          <p className="text-xs text-slate-400">
            Corpus: {data.corpus.chars.toLocaleString()} chars · {data.corpus.lines.toLocaleString()} lines (90/10 split).
            Note: BPC normalizes cross-entropy by characters so different vocabularies compare fairly.
          </p>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <SvgLineChart
          title="Training & Validation Loss (Nats / Token)"
          subtitle="Lower per-token loss reflects smaller vocab entropy (96 vs 512 choices)"
          series={lossSeries}
          yLabel="Loss"
        />
        <SvgLineChart
          title="Fair Comparison: Validation Bits-Per-Character (BPC)"
          subtitle="Lower BPC = better true compression of the underlying poetry text"
          series={bpcSeries}
          yLabel="Bits / Char"
        />
      </div>

      <div className="overflow-x-auto rounded-lg border border-slate-800 bg-slate-950/70">
        <table className="w-full text-left text-xs">
          <thead className="border-b border-slate-800 bg-slate-900/90 text-slate-300">
            <tr>
              <th className="px-4 py-2.5 font-semibold">Metric</th>
              <th className="px-4 py-2.5 font-semibold text-indigo-300">Char-GPT</th>
              <th className="px-4 py-2.5 font-semibold text-cyan-300">BPE-GPT</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-800/70 font-mono">
            {rows.map((r) => (
              <tr key={r.label} className="hover:bg-slate-900/40">
                <td className="px-4 py-2 font-sans text-slate-300">{r.label}</td>
                <td className="px-4 py-2 text-slate-200">{r.char ?? "—"}</td>
                <td className="px-4 py-2 text-slate-200">{r.bpe ?? "—"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}
