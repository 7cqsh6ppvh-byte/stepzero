import { Search, X } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import type { RunDetail } from "@/lib/types";
import { cn } from "@/lib/utils";

interface LogViewerProps {
  runs: RunDetail[];
  colorMap: Record<string, string>;
}

export function LogViewer({ runs, colorMap }: LogViewerProps) {
  const [activeRunId, setActiveRunId] = useState<string>("");
  const [filter, setFilter] = useState<string>("");

  const activeRun = runs.find((r) => r.meta.id === activeRunId) ?? runs[0] ?? null;

  useEffect(() => {
    if (activeRun && activeRun.meta.id !== activeRunId) {
      setActiveRunId(activeRun.meta.id);
    }
  }, [activeRun, activeRunId]);

  const lines = useMemo(() => {
    const raw = activeRun?.logs ?? [];
    const q = filter.trim().toLowerCase();
    if (!q) return raw;
    return raw.filter((l) => l.toLowerCase().includes(q));
  }, [activeRun, filter]);

  if (!activeRun) return null;

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2">
          {runs.map((r) => {
            const active = r.meta.id === activeRun.meta.id;
            return (
              <button
                key={r.meta.id}
                type="button"
                onClick={() => setActiveRunId(r.meta.id)}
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

        <div className="flex h-8 items-center gap-2 rounded-md border border-border bg-background px-3 focus-within:ring-2 focus-within:ring-ring">
          <Search className="h-4 w-4 text-muted-foreground" />
          <input
            value={filter}
            onChange={(e) => setFilter(e.target.value)}
            placeholder="Filter logs"
            className="w-48 bg-transparent text-[13px] text-foreground placeholder:text-muted-foreground focus:outline-none"
          />
          {filter && (
            <button
              type="button"
              onClick={() => setFilter("")}
              className="text-muted-foreground hover:text-foreground"
              aria-label="Clear filter"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          )}
        </div>
      </div>

      <div className="min-h-[420px] overflow-x-auto rounded-xl border border-border bg-card py-3 font-mono text-[13px] leading-6 tabular-nums">
        {lines.length === 0 ? (
          <div className="py-16 text-center text-muted-foreground">
            {activeRun.logs.length === 0
              ? "No stdout lines logged yet. Call monitor.log_text(...) to stream logs here."
              : "No lines match filter."}
          </div>
        ) : (
          <div>
            {lines.map((line, i) => {
              const isWarn = /\bWARN\b|\bERROR\b|spike/i.test(line);
              return (
                <div
                  key={i}
                  className={cn(
                    "grid grid-cols-[40px_1fr] gap-4 border-l-2 px-3 hover:bg-accent/50",
                    isWarn ? "border-warn bg-warn/[0.06] text-warn" : "border-transparent",
                  )}
                >
                  <span className="select-none text-right text-muted-foreground/60">
                    {i + 1}
                  </span>
                  <span className="whitespace-pre-wrap break-all">{line}</span>
                </div>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
}
