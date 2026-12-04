import { useMemo } from "react";
import { Background, Controls, MarkerType, ReactFlow, type Edge, type Node as FlowNode } from "@xyflow/react";
import "@xyflow/react/dist/style.css";
import { GRAPH_EDGES, GRAPH_NODES, computePath, edgeKey } from "@/lib/agentGraph";
import { useSettings } from "@/store/useSettings";

/** The whole agent graph with this run's path highlighted. `order` = node names in the order they ran. */
export function GraphView({ order, finished, height = 480 }: { order: string[]; finished: boolean; height?: number }) {
  const theme = useSettings((s) => s.theme);
  const path = useMemo(() => computePath(order, finished), [order, finished]);

  const nodes: FlowNode[] = GRAPH_NODES.map((n) => {
    const visited = path.visited.has(n.id);
    return {
      id: n.id, position: { x: n.x, y: n.y }, data: { label: n.label },
      draggable: false, selectable: false, connectable: false,
      className: path.current === n.id ? "animate-pulse" : undefined,
      style: {
        width: n.io ? 90 : 150, fontSize: 12, borderRadius: n.io ? 999 : 12, padding: 6, textAlign: "center",
        color: "hsl(var(--foreground))", background: visited ? "hsl(var(--primary) / 0.14)" : "hsl(var(--card))",
        border: `1.5px solid ${visited ? "hsl(var(--primary))" : "hsl(var(--border))"}`, opacity: visited ? 1 : 0.6,
      },
    };
  });

  const edges: Edge[] = GRAPH_EDGES.map((e) => {
    const key = edgeKey(e.source, e.target);
    const count = path.edgeCounts[key] ?? 0;
    const taken = count > 0;
    const color = taken ? "hsl(var(--primary))" : "hsl(var(--border))";
    // Loop edges show how many times they were taken; any other edge shows a count only if it repeated.
    const label = e.loop ? (taken ? `${e.label} ×${count}` : e.label) : count > 1 ? `×${count}` : e.label;
    return {
      id: key, source: e.source, target: e.target, label, animated: taken && !finished,
      markerEnd: { type: MarkerType.ArrowClosed, color },
      style: { stroke: color, strokeWidth: taken ? 2.2 : 1.2, strokeDasharray: taken ? undefined : "4 4" },
      labelStyle: { fontSize: 10, fill: "hsl(var(--muted-foreground))" },
      labelBgStyle: { fill: "hsl(var(--background))" }, labelBgPadding: [4, 2] as [number, number], labelBgBorderRadius: 4,
    };
  });

  return (
    <div style={{ height }} className="w-full overflow-hidden rounded-xl border" role="img"
         aria-label={`Agent graph. Path taken: ${[...path.visited].join(", ")}`}>
      <ReactFlow nodes={nodes} edges={edges} fitView fitViewOptions={{ padding: 0.12 }} minZoom={0.2} colorMode={theme}
                 nodesDraggable={false} nodesConnectable={false} elementsSelectable={false}>
        <Background />
        <Controls showInteractive={false} />
      </ReactFlow>
    </div>
  );
}
