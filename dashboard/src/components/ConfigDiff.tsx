import { useMemo, useState } from "react";
import { Switch } from "@/components/ui/switch";
import { flattenConfig } from "@/lib/format";
import type { RunDetail } from "@/lib/types";
import { cn } from "@/lib/utils";

interface ConfigDiffProps {
  runs: RunDetail[];
  colorMap: Record<string, string>;
}

export function ConfigDiff({ runs, colorMap }: ConfigDiffProps) {
  const [diffOnly, setDiffOnly] = useState(runs.length > 1);

  const rows = useMemo(() => {
    const flattened = runs.map((r) => flattenConfig(r.config));
    const keySet = new Set<string>();
    flattened.forEach((f) => Object.keys(f).forEach((k) => keySet.add(k)));

    return Array.from(keySet)
      .sort()
      .map((key) => {
        const values = flattened.map((f) => f[key] ?? "—");
        const differs = new Set(values).size > 1;
        return { key, values, differs };
      })
      .filter((row) => !diffOnly || runs.length <= 1 || row.differs);
  }, [runs, diffOnly]);

  if (runs.length === 0) return null;

  return (
    <div className="overflow-hidden rounded-xl border border-border bg-card">
      <div className="flex items-center justify-between border-b border-border px-5 py-4">
        <div>
          <h3 className="text-[14px] font-medium text-foreground">Configuration</h3>
          <p className="mt-0.5 text-[13px] text-muted-foreground tabular-nums">
            {rows.length} {rows.length === 1 ? "field" : "fields"} shown
          </p>
        </div>
        {runs.length > 1 && (
          <label className="flex cursor-pointer items-center gap-2 text-[12px] text-muted-foreground">
            <span>Differences only</span>
            <Switch checked={diffOnly} onCheckedChange={setDiffOnly} />
          </label>
        )}
      </div>

      <div className="overflow-x-auto">
        <table className="w-full border-collapse text-left text-[12.5px]">
          <thead>
            <tr className="border-b border-border text-[13px] text-muted-foreground">
              <th className="w-[260px] py-2.5 pr-4 pl-5 font-medium">Parameter</th>
              {runs.map((r) => (
                <th key={r.meta.id} className="px-4 py-2.5 font-medium text-foreground">
                  <span className="inline-flex items-center gap-2">
                    <span
                      className="h-2 w-2 rounded-full"
                      style={{ backgroundColor: colorMap[r.meta.id] }}
                    />
                    <span>{r.meta.name}</span>
                  </span>
                </th>
              ))}
            </tr>
          </thead>
          <tbody className="divide-y divide-border/60">
            {rows.length === 0 ? (
              <tr>
                <td colSpan={runs.length + 1} className="py-12 text-center text-muted-foreground">
                  Selected runs share identical configuration.
                </td>
              </tr>
            ) : (
              rows.map((row) => (
                <tr
                  key={row.key}
                  className={cn(
                    "transition-colors hover:bg-secondary/40",
                    row.differs && runs.length > 1 && "bg-link/[0.06]",
                  )}
                >
                  <td className="py-2.5 pr-4 pl-5 font-mono text-[12px] text-muted-foreground">
                    {row.key}
                  </td>
                  {row.values.map((val, i) => (
                    <td
                      key={`${row.key}-${runs[i].meta.id}`}
                      className={cn(
                        "px-4 py-2.5 font-mono text-[12px] tabular-nums",
                        row.differs && runs.length > 1
                          ? "font-medium text-foreground"
                          : "text-foreground/75",
                      )}
                    >
                      {val}
                    </td>
                  ))}
                </tr>
              ))
            )}
          </tbody>
        </table>
      </div>
    </div>
  );
}
