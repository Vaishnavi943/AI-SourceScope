import { lazy, Suspense } from "react";

// React Flow is large, so it is only downloaded when someone opens a graph.
const GraphView = lazy(() => import("@/components/GraphView").then((m) => ({ default: m.GraphView })));

export function GraphPanel({ order, finished, height }: { order: string[]; finished: boolean; height?: number }) {
  return (
    <Suspense fallback={<div className="h-48 animate-pulse rounded-xl border bg-muted" />}>
      <GraphView order={order} finished={finished} height={height} />
    </Suspense>
  );
}
