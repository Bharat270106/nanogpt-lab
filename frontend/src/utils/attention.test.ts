import { describe, expect, it } from "vitest";
import { appendAttentionRow, initAttentionMatrix } from "./attention";

describe("incremental causal attention matrix", () => {
  it("initializes lower-triangular prompt rows and appends generated rows immutably", () => {
    const promptSlices: number[][][][] = [
      [
        [[1.0], [0.4, 0.6]],
        [[1.0], [0.2, 0.8]],
      ],
    ];

    const initial = initAttentionMatrix(1, 2, promptSlices);
    expect(initial).toHaveLength(1);
    expect(initial[0]).toHaveLength(2);
    expect(initial[0][0]).toEqual([[1.0], [0.4, 0.6]]);

    const next = appendAttentionRow(initial, [
      [
        [0.2, 0.3, 0.5],
        [0.1, 0.4, 0.5],
      ],
    ]);

    expect(initial[0][0]).toHaveLength(2);
    expect(next[0][0]).toEqual([[1.0], [0.4, 0.6], [0.2, 0.3, 0.5]]);
    expect(next[0][1][2]).toEqual([0.1, 0.4, 0.5]);
  });
});
