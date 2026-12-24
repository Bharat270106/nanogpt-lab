import { afterEach, describe, expect, it, vi } from "vitest";
import { streamGenerate } from "./client";

describe("streamGenerate error and EOF handling", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("formats Pydantic 422 array detail as a plain string", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        new Response(
          JSON.stringify({
            detail: [{ loc: ["body", "temperature"], msg: "Input should be greater than 0", type: "greater_than" }],
          }),
          { status: 422, headers: { "Content-Type": "application/json" } },
        ),
      ),
    );

    const onError = vi.fn();
    await streamGenerate(
      { model: "bpe", prompt: "hi", max_new_tokens: 4, temperature: 0, top_k: 5 },
      { onPrompt: vi.fn(), onToken: vi.fn(), onDone: vi.fn(), onError },
    );

    expect(onError).toHaveBeenCalledTimes(1);
    expect(typeof onError.mock.calls[0][0]).toBe("string");
    expect(onError.mock.calls[0][0]).toContain("Input should be greater than 0");
  });

  it("reports an error when SSE stream hits EOF without a done event or receives event:error", async () => {
    const encoder = new TextEncoder();
    const truncatedBody = new ReadableStream({
      start(controller) {
        controller.enqueue(encoder.encode('event: prompt\ndata: {"tokens":[],"attentions":[],"effective_max_new_tokens":1,"clamped":false}\n\n'));
        controller.close();
      },
    });
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response(truncatedBody, { status: 200 })));

    const onError = vi.fn();
    const onDone = vi.fn();
    await streamGenerate(
      { model: "bpe", prompt: "hi", max_new_tokens: 1, temperature: 0.8, top_k: 5 },
      { onPrompt: vi.fn(), onToken: vi.fn(), onDone, onError },
    );

    expect(onDone).not.toHaveBeenCalled();
    expect(onError).toHaveBeenCalledTimes(1);

    const errorEventBody = new ReadableStream({
      start(controller) {
        controller.enqueue(encoder.encode('event: error\ndata: {"detail":"CUDA error mid-stream"}\n\n'));
        controller.close();
      },
    });
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response(errorEventBody, { status: 200 })));
    const onError2 = vi.fn();
    await streamGenerate(
      { model: "bpe", prompt: "hi", max_new_tokens: 1, temperature: 0.8, top_k: 5 },
      { onPrompt: vi.fn(), onToken: vi.fn(), onDone: vi.fn(), onError: onError2 },
    );
    expect(onError2).toHaveBeenCalledWith("CUDA error mid-stream");
  });
});
