import type {
  BenchmarksResponse,
  DoneEvent,
  GenerateRequest,
  HealthResponse,
  PromptEvent,
  TokenEvent,
  TokenizeCompareResponse,
} from "../types/api";

export interface StreamHandlers {
  onPrompt: (event: PromptEvent) => void;
  onToken: (event: TokenEvent) => void;
  onDone: (event: DoneEvent) => void;
  onError: (message: string) => void;
}

async function readErrorDetail(resp: Response): Promise<string> {
  try {
    const json = (await resp.json()) as { detail?: string };
    if (json.detail) return json.detail;
  } catch {
    // ignore JSON parse failure
  }
  return `Request failed with HTTP ${resp.status}`;
}

export async function fetchHealth(): Promise<HealthResponse> {
  const resp = await fetch("/api/health");
  if (!resp.ok) throw new Error(await readErrorDetail(resp));
  return (await resp.json()) as HealthResponse;
}

export async function fetchBenchmarks(): Promise<BenchmarksResponse> {
  const resp = await fetch("/api/benchmarks");
  if (!resp.ok) throw new Error(await readErrorDetail(resp));
  return (await resp.json()) as BenchmarksResponse;
}

export async function compareTokenizers(text: string): Promise<TokenizeCompareResponse> {
  const resp = await fetch("/api/tokenize/compare", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text }),
  });
  if (!resp.ok) throw new Error(await readErrorDetail(resp));
  return (await resp.json()) as TokenizeCompareResponse;
}

export async function streamGenerate(
  req: GenerateRequest,
  handlers: StreamHandlers,
  signal?: AbortSignal,
): Promise<void> {
  const resp = await fetch("/api/generate/stream", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(req),
    signal,
  });

  if (!resp.ok) {
    handlers.onError(await readErrorDetail(resp));
    return;
  }
  if (!resp.body) {
    handlers.onError("Response body is empty.");
    return;
  }

  const reader = resp.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  const processBlock = (block: string) => {
    const trimmed = block.trim();
    if (!trimmed) return;
    let eventName = "message";
    let dataStr = "";
    for (const line of trimmed.split(/\r?\n/)) {
      if (line.startsWith("event:")) {
        eventName = line.slice(6).trim();
      } else if (line.startsWith("data:")) {
        dataStr = line.slice(5).trim();
      }
    }
    if (!dataStr) return;
    const payload = JSON.parse(dataStr);
    if (eventName === "prompt") handlers.onPrompt(payload as PromptEvent);
    else if (eventName === "token") handlers.onToken(payload as TokenEvent);
    else if (eventName === "done") handlers.onDone(payload as DoneEvent);
  };

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const parts = buffer.split("\n\n");
    buffer = parts.pop() ?? "";
    for (const part of parts) {
      processBlock(part);
    }
  }
  if (buffer.trim()) {
    processBlock(buffer);
  }
}
