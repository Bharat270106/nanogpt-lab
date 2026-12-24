/**
 * Lower-triangular causal attention tensor: [layer][head][queryPos][keyPos].
 * Each query row i has length i + 1 (keys 0..i).
 */
export type AttentionMatrix = number[][][][];

export function initAttentionMatrix(
  nLayer: number,
  nHead: number,
  promptSlices: number[][][][],
): AttentionMatrix {
  return Array.from({ length: nLayer }, (_, l) =>
    Array.from({ length: nHead }, (_, h) =>
      (promptSlices[l]?.[h] ?? []).map((row) => [...row]),
    ),
  );
}

export function appendAttentionRow(
  matrix: AttentionMatrix,
  stepRows: number[][][],
): AttentionMatrix {
  return matrix.map((layerHeads, l) =>
    layerHeads.map((headRows, h) => [...headRows, [...(stepRows[l]?.[h] ?? [])]]),
  );
}

export function formatTokenLabel(text: string): string {
  if (text === "\n") return "↵";
  if (text === " ") return "·";
  return text.replace(/\n/g, "↵").replace(/ /g, "·");
}
