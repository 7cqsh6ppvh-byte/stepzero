import { Maximize2, Minimize2 } from "lucide-react";
import { useMemo } from "react";
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { InfoTip } from "@/components/InfoTip";
import {
  type ChartSpec,
  emaSmooth,
  formatCompact,
  formatDuration,
  formatMetric,
  formatTick,
  getXValue,
} from "@/lib/format";
import type { RunDetail } from "@/lib/types";
import { cn } from "@/lib/utils";

interface MetricChartProps {
  spec: ChartSpec;
  runs: RunDetail[];
  colorMap: Record<string, string>;
  xMode: "step" | "tokens" | "wall_time";
  smoothing: number;
  logScale: boolean;
  expanded: boolean;
  onToggleExpand: () => void;
}

const AXIS_TICK = { fontSize: 12, fill: "var(--muted-foreground)" };

export function MetricChart({
  spec,
  runs,
  colorMap,
  xMode,
  smoothing,
  logScale,
  expanded,
  onToggleExpand,
}: MetricChartProps) {
  const activeRuns = useMemo(
    () =>
      runs.filter((r) =>
        r.metrics.some((pt) => typeof pt[spec.key] === "number" && !Number.isNaN(pt[spec.key]!)),
      ),
    [runs, spec.key],
  );

  const { data, latestByRun, canLog } = useMemo(() => {
    const byX = new Map<number, Record<string, number | null>>();
    const latest: Record<string, number> = {};
    let minPositive = Infinity;

    for (const run of activeRuns) {
      const points = run.metrics.filter((pt) => typeof pt[spec.key] === "number");
      const rawVals = points.map((pt) => pt[spec.key] as number);
      const smoothVals = emaSmooth(rawVals, smoothing);

      points.forEach((pt, idx) => {
        const x = getXValue(pt, xMode);
        const raw = rawVals[idx];
        const sm = smoothVals[idx] ?? raw;
        if (raw <= 0 || sm <= 0) minPositive = 0;
        else minPositive = Math.min(minPositive, raw, sm);

        let row = byX.get(x);
        if (!row) {
          row = { x };
          byX.set(x, row);
        }
        row[run.meta.id] = sm;
        row[`${run.meta.id}__raw`] = raw;
        latest[run.meta.id] = raw;
      });
    }

    const sorted = Array.from(byX.values()).sort((a, b) => (a.x ?? 0) - (b.x ?? 0));
    return {
      data: sorted,
      latestByRun: latest,
      canLog: Boolean(spec.allowLog && minPositive > 0),
    };
  }, [activeRuns, spec.key, spec.allowLog, xMode, smoothing]);

  if (activeRuns.length === 0) return null;

  const useLog = logScale && canLog;
  const formatX = (v: number) =>
    xMode === "wall_time" ? formatDuration(v) : formatCompact(v, 1);

  return (
    <div
      className={cn(
        "group flex flex-col rounded-xl border border-border bg-card",
        expanded && "xl:col-span-2",
      )}
    >
      <div className="flex items-start justify-between gap-4 px-5 pt-4">
        <div className="flex items-center gap-1.5">
          <h3 className="text-[14px] font-medium">{spec.title}</h3>
          {spec.description && <InfoTip text={spec.description} />}
          <button
            type="button"
            onClick={onToggleExpand}
            aria-label={expanded ? "Restore chart" : "Expand chart"}
            className="hidden h-6 w-6 items-center justify-center rounded-md text-muted-foreground opacity-0 transition-opacity hover:bg-accent hover:text-foreground group-hover:opacity-100 focus-visible:opacity-100 xl:inline-flex"
          >
            {expanded ? <Minimize2 className="h-3.5 w-3.5" /> : <Maximize2 className="h-3.5 w-3.5" />}
          </button>
        </div>

        <div className="flex flex-wrap items-center justify-end gap-x-4 gap-y-1">
          {activeRuns.map((r) => (
            <span
              key={r.meta.id}
              className="inline-flex items-center gap-1.5 text-[14px] font-medium tabular-nums"
            >
              <span
                className="h-2 w-2 rounded-full"
                style={{ backgroundColor: colorMap[r.meta.id] }}
              />
              {formatMetric(latestByRun[r.meta.id], spec.key)}
            </span>
          ))}
        </div>
      </div>

      <div className={cn("w-full px-2 pt-3 pb-3", expanded ? "h-[380px]" : "h-[240px]")}>
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={data} syncId="stepzero" margin={{ top: 8, right: 16, left: 0, bottom: 0 }}>
            <CartesianGrid vertical={false} stroke="var(--border)" />
            <XAxis
              dataKey="x"
              type="number"
              domain={["dataMin", "dataMax"]}
              tickFormatter={formatX}
              tick={AXIS_TICK}
              axisLine={false}
              tickLine={false}
              minTickGap={40}
              dy={6}
            />
            <YAxis
              scale={useLog ? "log" : "auto"}
              domain={useLog ? ["auto", "auto"] : (spec.domain ?? ["auto", "auto"])}
              tickFormatter={(v) => formatTick(v, spec.key)}
              tick={AXIS_TICK}
              axisLine={false}
              tickLine={false}
              tickCount={5}
              width={48}
            />
            <Tooltip
              cursor={{ stroke: "var(--muted-foreground)", strokeOpacity: 0.4, strokeWidth: 1 }}
              content={({ active, payload, label }) => {
                if (!active || !payload?.length) return null;
                const seen = new Set<string>();
                const items = payload.filter((entry) => {
                  const key = String(entry.dataKey);
                  if (key.endsWith("__raw") || seen.has(key)) return false;
                  seen.add(key);
                  return true;
                });
                if (!items.length) return null;
                return (
                  <div className="min-w-[180px] rounded-lg border border-border bg-popover px-3 py-2.5 text-[13px] shadow-[0_8px_30px_rgba(0,0,0,0.12)]">
                    <div className="mb-2 text-[12px] text-muted-foreground tabular-nums">
                      {xMode === "step"
                        ? `Step ${label}`
                        : xMode === "tokens"
                          ? `${formatCompact(Number(label), 2)} tokens`
                          : formatDuration(Number(label))}
                    </div>
                    <div className="space-y-1.5">
                      {items.map((item) => {
                        const run = activeRuns.find((r) => r.meta.id === item.dataKey);
                        if (!run) return null;
                        return (
                          <div key={run.meta.id} className="flex items-center justify-between gap-4">
                            <span className="flex min-w-0 items-center gap-2">
                              <span
                                className="h-2 w-2 shrink-0 rounded-full"
                                style={{ backgroundColor: colorMap[run.meta.id] }}
                              />
                              <span className="max-w-[160px] truncate">{run.meta.name}</span>
                            </span>
                            <span className="font-medium tabular-nums">
                              {formatMetric(Number(item.value), spec.key)}
                            </span>
                          </div>
                        );
                      })}
                    </div>
                  </div>
                );
              }}
            />

            {smoothing > 0 &&
              activeRuns.map((run) => (
                <Line
                  key={`${run.meta.id}__raw`}
                  type="monotone"
                  dataKey={`${run.meta.id}__raw`}
                  stroke={colorMap[run.meta.id]}
                  strokeOpacity={0.2}
                  strokeWidth={1}
                  dot={false}
                  activeDot={false}
                  connectNulls
                  isAnimationActive={false}
                />
              ))}

            {activeRuns.map((run) => (
              <Line
                key={run.meta.id}
                type="monotone"
                dataKey={run.meta.id}
                stroke={colorMap[run.meta.id]}
                strokeWidth={1.75}
                dot={false}
                activeDot={{ r: 4, strokeWidth: 2, stroke: "var(--card)" }}
                connectNulls
                isAnimationActive={false}
              />
            ))}
          </LineChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}
