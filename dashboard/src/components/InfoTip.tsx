import { Info } from "lucide-react";
import { Tooltip as TooltipPrimitive } from "radix-ui";
import { cn } from "@/lib/utils";

interface InfoTipProps {
  text: string;
  className?: string;
  side?: "top" | "bottom" | "left" | "right";
}

export function InfoTip({ text, className, side = "top" }: InfoTipProps) {
  return (
    <TooltipPrimitive.Root delayDuration={120}>
      <TooltipPrimitive.Trigger asChild>
        <span
          role="note"
          aria-label={text}
          className={cn(
            "inline-flex cursor-help items-center justify-center text-muted-foreground/55 transition-colors hover:text-foreground",
            className,
          )}
        >
          <Info className="h-3.5 w-3.5" />
        </span>
      </TooltipPrimitive.Trigger>
      <TooltipPrimitive.Portal>
        <TooltipPrimitive.Content
          side={side}
          sideOffset={8}
          className="z-50 max-w-[270px] rounded-lg border border-border bg-popover px-3 py-2 text-[12px] leading-relaxed font-normal text-popover-foreground shadow-[0_8px_30px_rgba(0,0,0,0.2)] animate-in fade-in-0 zoom-in-95"
        >
          {text}
        </TooltipPrimitive.Content>
      </TooltipPrimitive.Portal>
    </TooltipPrimitive.Root>
  );
}
