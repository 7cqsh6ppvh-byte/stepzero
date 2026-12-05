import { useEffect, useState } from "react";
import { ScrollArea } from "@/components/ui/scroll-area";
import type { RunDetail } from "@/lib/types";
import { cn } from "@/lib/utils";

interface RolloutViewerProps {
  runs: RunDetail[];
  colorMap: Record<string, string>;
}

export function RolloutViewer({ runs, colorMap }: RolloutViewerProps) {
  const runsWithSamples = runs.filter((r) => r.samples.length > 0);
  const [activeRunId, setActiveRunId] = useState<string>("");
  const [sampleIdx, setSampleIdx] = useState<number>(0);

  const activeRun =
    runsWithSamples.find((r) => r.meta.id === activeRunId) ?? runsWithSamples[0] ?? null;

  useEffect(() => {
    if (activeRun && activeRun.meta.id !== activeRunId) {
      setActiveRunId(activeRun.meta.id);
      setSampleIdx(Math.max(0, activeRun.samples.length - 1));
    }
  }, [activeRun, activeRunId]);

  if (!activeRun) {
    return (
      <div className="panel-surface rounded-xl px-6 py-16 text-center text-[13px] text-muted-foreground">
        No samples or rollouts logged yet. Call{" "}
        <code className="rounded bg-secondary px-1.5 py-0.5 font-mono text-xs text-foreground">
          monitor.log_sample(...)
        </code>{" "}
        during eval.
      </div>
    );
  }

  const samples = activeRun.samples;
  const clampedIdx = Math.min(sampleIdx, samples.length - 1);
  const current = samples[clampedIdx] ?? samples[0];
  const hasReward = typeof current.reward === "number";
  const passed = hasReward && (current.reward ?? 0) >= 0.5;

  return (
    <div className="space-y-4">
      {/* Run picker */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2">
          {runsWithSamples.map((r) => {
            const active = r.meta.id === activeRun.meta.id;
            return (
              <button
                key={r.meta.id}
                type="button"
                onClick={() => {
                  setActiveRunId(r.meta.id);
                  setSampleIdx(Math.max(0, r.samples.length - 1));
                }}
                className={cn(
                  "inline-flex h-8 items-center gap-2 rounded-md border px-3 text-[13px] transition-colors",
                  active
                    ? "border-input bg-secondary text-foreground"
                    : "border-border text-muted-foreground hover:text-foreground",
                )}
              >
                <span
                  className="h-2 w-2 rounded-full"
                  style={{ backgroundColor: colorMap[r.meta.id] }}
                />
                {r.meta.name}
              </button>
            );
          })}
        </div>
        <span className="font-mono text-[11.5px] text-muted-foreground tabular-nums">
          {samples.length} logged {samples.length === 1 ? "episode" : "episodes"}
        </span>
      </div>

      {/* Split-pane rollout explorer */}
      <div className="panel-surface grid min-h-[520px] grid-cols-1 overflow-hidden rounded-xl md:grid-cols-[270px_1fr]">
        {/* Left pane: episode list */}
        <div className="border-b border-border bg-muted/30 md:border-r md:border-b-0">
          <ScrollArea className="max-h-[240px] md:h-[580px] md:max-h-none">
            <div className="divide-y divide-border/60 p-2">
              {samples.map((s, idx) => {
                const selected = idx === clampedIdx;
                const sHasReward = typeof s.reward === "number";
                const sPass = sHasReward && (s.reward ?? 0) >= 0.5;
                return (
                  <button
                    key={`${s.step}-${idx}`}
                    type="button"
                    onClick={() => setSampleIdx(idx)}
                    className={cn(
                      "flex w-full flex-col gap-1.5 rounded-lg px-3 py-3 text-left transition-colors",
                      selected
                        ? "bg-secondary text-foreground"
                        : "text-foreground/75 hover:bg-secondary/50",
                    )}
                  >
                    <div className="flex items-center justify-between gap-2 font-mono text-[12px] tabular-nums">
                      <span className="font-medium">step {s.step}</span>
                      {sHasReward ? (
                        <span
                          className={cn(
                            "text-[12px] font-medium",
                            sPass ? "text-good" : "text-destructive",
                          )}
                        >
                          {s.reward?.toFixed(2)}
                        </span>
                      ) : (
                        <span className="text-[10.5px] text-muted-foreground">sample</span>
                      )}
                    </div>
                    <p className="line-clamp-2 text-[12px] leading-snug text-muted-foreground">
                      {s.prompt}
                    </p>
                    <div className="flex items-center gap-2.5 font-mono text-[10.5px] text-muted-foreground/85 tabular-nums">
                      {s.turns && <span>{s.turns.length} turns</span>}
                      {typeof s.advantage === "number" && (
                        <span>
                          adv {s.advantage >= 0 ? "+" : ""}
                          {s.advantage.toFixed(2)}
                        </span>
                      )}
                      {typeof s.kl === "number" && <span>kl {s.kl.toFixed(3)}</span>}
                    </div>
                  </button>
                );
              })}
            </div>
          </ScrollArea>
        </div>

        {/* Right pane: trajectory */}
        <div className="min-w-0">
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-border px-6 py-3 font-mono text-[12px] tabular-nums">
            <div className="flex flex-wrap items-center gap-3">
              <span className="font-medium text-foreground">step {current.step}</span>
              {hasReward && (
                <span
                  className={cn(
                    "inline-flex items-center gap-1.5 rounded-full border border-border px-2.5 py-0.5 text-[12px] font-medium",
                    passed ? "text-good" : "text-destructive",
                  )}
                >
                  reward {current.reward?.toFixed(2)}
                </span>
              )}
              {typeof current.advantage === "number" && (
                <span className="text-muted-foreground">
                  adv {current.advantage >= 0 ? "+" : ""}
                  {current.advantage.toFixed(2)}
                </span>
              )}
              {typeof current.kl === "number" && (
                <span className="text-muted-foreground">kl {current.kl.toFixed(4)}</span>
              )}
            </div>

            {current.meta && (
              <div className="flex flex-wrap items-center gap-2 text-[11px] text-muted-foreground">
                {Object.entries(current.meta).map(([k, v]) => (
                  <span key={k} className="rounded bg-secondary px-2 py-0.5">
                    {k}={String(v)}
                  </span>
                ))}
              </div>
            )}
          </div>

          <div className="p-6">
            {current.turns && current.turns.length > 0 ? (
              <div className="space-y-3">
                {current.turns.map((turn, idx) => {
                  const isTool = turn.role === "tool";
                  const isAssistant = turn.role === "assistant";
                  return (
                    <div
                      key={idx}
                      className={cn(
                        "rounded-lg border px-4 py-3",
                        isTool
                          ? "border-dashed border-border bg-muted/40"
                          : isAssistant
                            ? "border-border bg-background/50"
                            : "border-border/70 bg-secondary/40",
                      )}
                    >
                      <div className="mb-1.5 flex items-center justify-between gap-2">
                        <span
                          className={cn(
                            "text-[12px] font-medium capitalize",
                            isAssistant ? "text-foreground" : "text-muted-foreground",
                          )}
                        >
                          {turn.role}
                        </span>
                        {turn.masked && (
                          <span
                            className="rounded-full border border-border px-2 py-px font-mono text-[11px] text-warn"
                            title="Labels set to -100, so these tokens add nothing to the loss"
                          >
                            masked −100
                          </span>
                        )}
                      </div>

                      <p
                        className={cn(
                          "whitespace-pre-wrap leading-relaxed",
                          isTool
                            ? "font-mono text-[12px] text-muted-foreground"
                            : "text-[13.5px] text-foreground",
                        )}
                      >
                        {turn.content}
                      </p>

                      {turn.tool_call && (
                        <div className="mt-2.5 rounded-md border border-border bg-background px-3 py-1.5 font-mono text-[12px] text-link">
                          → {turn.tool_call}
                        </div>
                      )}
                    </div>
                  );
                })}
              </div>
            ) : (
              <div className="space-y-4">
                <div className="rounded-lg bg-secondary/50 p-4">
                  <div className="mb-1.5 text-[12px] font-medium text-muted-foreground">Prompt</div>
                  <p className="font-mono text-[13px] leading-relaxed text-foreground/85">
                    {current.prompt}
                  </p>
                </div>
                <div className="rounded-lg border border-border bg-background/40 p-4">
                  <div className="mb-1.5 text-[12px] font-medium text-foreground">Completion</div>
                  <p className="text-[14px] leading-7 text-foreground">
                    <span className="text-muted-foreground">{current.prompt}</span>
                    <span>{current.completion}</span>
                  </p>
                </div>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
