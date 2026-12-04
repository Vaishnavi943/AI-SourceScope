// Run:  npm test   (Node 22+, runs TypeScript directly; no packages needed)
import test from "node:test";
import assert from "node:assert/strict";
import { idleState, reduceAgentEvent, resumeTurn, startTurn } from "../src/lib/agentEvents.ts";
import { GRAPH_EDGES, GRAPH_NODES, computePath, edgeKey } from "../src/lib/agentGraph.ts";
import { fragmentsOf, underlineTree } from "../src/lib/underline.ts";

const feed = (s: any, evs: [string, any][]) => evs.reduce((acc, [e, d]) => reduceAgentEvent(acc, e, d), s);

test("timeline: start/end pair up, parallel retrieves, tokens, final", () => {
  let s: any = startTurn("q", "t1");
  s = feed(s, [
    ["node_start", { node: "route_question" }], ["node_end", { node: "route_question", summary: "doc_question", ms: 12 }],
    ["node_start", { node: "retrieve", detail: "a" }], ["node_start", { node: "retrieve", detail: "b" }],
    ["node_end", { node: "retrieve", summary: "Retrieved 5 for a", ms: 30 }],
  ]);
  assert.deepEqual(s.steps.map((x: any) => [x.node, x.status]), [["route_question", "done"], ["retrieve", "done"], ["retrieve", "running"]]);
  assert.equal(s.steps[1].detail, "a");
  s = feed(s, [["node_end", { node: "retrieve", summary: "Retrieved 5 for b", ms: 31 }], ["node_start", { node: "generate" }],
    ["token", { text: "Use " }], ["token", { text: "CORS [1]." }]]);
  assert.equal(s.answer, "Use CORS [1].");
  s = feed(s, [["node_end", { node: "generate", summary: "Answered", ms: 900 }], ["final", { answer: "Use CORS [1].", thread_id: "t1", run_id: "t1:3" }]]);
  assert.equal(s.status, "done"); assert.equal(s.threadId, "t1"); assert.ok(s.steps.every((x: any) => x.status === "done"));
});

test("a second generate (regeneration) clears the streamed answer", () => {
  let s: any = feed(startTurn("q", "t"), [["node_start", { node: "generate" }], ["token", { text: "old answer" }], ["node_end", { node: "generate", summary: "x", ms: 1 }],
    ["node_start", { node: "check_grounding" }], ["node_end", { node: "check_grounding", summary: "1 unsupported", ms: 1 }], ["node_start", { node: "generate" }]]);
  assert.equal(s.answer, ""); assert.equal(s.steps.filter((x: any) => x.node === "generate").length, 2);
  s = feed(s, [["token", { text: "new" }]]);
  assert.equal(s.answer, "new");
});

test("clarification: pause, then resume reuses the paused row", () => {
  let s: any = feed(startTurn("how do I set it up?", "t9"), [
    ["node_start", { node: "route_question" }], ["node_end", { node: "route_question", summary: "ambiguous", ms: 5 }],
    ["node_start", { node: "prepare_clarification" }], ["node_end", { node: "prepare_clarification", summary: "Needs clarification", ms: 400 }],
    ["node_start", { node: "ask_clarification" }],
    ["interrupt", { thread_id: "t9", node: "ask_clarification", question: "Which topic?", options: ["CORS", "Middleware"] }],
  ]);
  assert.equal(s.status, "paused"); assert.deepEqual(s.clarification.options, ["CORS", "Middleware"]);
  assert.equal(s.steps.at(-1).status, "paused");
  s = resumeTurn(s);
  assert.equal(s.status, "running"); assert.equal(s.clarification, null);
  const n = s.steps.length;
  s = feed(s, [["node_start", { node: "ask_clarification" }], ["node_end", { node: "ask_clarification", summary: "User chose: CORS", ms: 2 }]]);
  assert.equal(s.steps.length, n);                                    // no duplicate row
  assert.deepEqual([s.steps.at(-1).status, s.steps.at(-1).summary], ["done", "User chose: CORS"]);
});

test("error and unknown events", () => {
  assert.equal(feed(startTurn("q", "t"), [["error", { message: "boom" }]]).error, "boom");
  const s = startTurn("q", "t"); assert.equal(reduceAgentEvent(s, "mystery", {}), s);
  assert.equal(idleState().status, "idle");
});

test("graph definition is consistent", () => {
  const ids = new Set(GRAPH_NODES.map((n) => n.id));
  for (const e of GRAPH_EDGES) { assert.ok(ids.has(e.source) && ids.has(e.target), `${e.source}>${e.target}`); }
  assert.equal(new Set(GRAPH_EDGES.map((e) => edgeKey(e.source, e.target))).size, GRAPH_EDGES.length);
  assert.equal(new Set(GRAPH_NODES.map((n) => `${n.x},${n.y}`)).size, GRAPH_NODES.length);       // no two nodes on the same spot
});

test("path: happy path", () => {
  const p = computePath(["route_question", "retrieve", "retrieve", "grade_documents", "generate", "check_grounding"], true);
  assert.deepEqual([...p.visited].sort(), ["check_grounding", "end", "finalize", "generate", "grade_documents", "retrieve", "route_question", "start"]);
  assert.equal(p.edgeCounts[edgeKey("retrieve", "grade_documents")], 1);       // parallel duplicates collapse
  assert.equal(p.edgeCounts[edgeKey("check_grounding", "finalize")], 1); assert.equal(p.current, null);
  assert.equal(p.edgeCounts[edgeKey("grade_documents", "rewrite_query")], undefined);
});

test("path: loops are counted on the loop edges", () => {
  const p = computePath(["route_question", "retrieve", "grade_documents", "rewrite_query", "retrieve", "grade_documents", "rewrite_query", "retrieve",
    "grade_documents", "abstain"], true);
  assert.equal(p.edgeCounts[edgeKey("rewrite_query", "retrieve")], 2);
  assert.equal(p.edgeCounts[edgeKey("grade_documents", "abstain")], 1); assert.equal(p.edgeCounts[edgeKey("abstain", "finalize")], 1);
  const g = computePath(["route_question", "retrieve", "grade_documents", "generate", "check_grounding", "generate", "check_grounding"], true);
  assert.equal(g.edgeCounts[edgeKey("check_grounding", "generate")], 1);
  assert.equal(g.edgeCounts[edgeKey("generate", "check_grounding")], 2);
});

test("path: a running or paused run has a current node and no finalize", () => {
  const p = computePath(["route_question", "prepare_clarification", "ask_clarification"], false);
  assert.equal(p.current, "ask_clarification"); assert.ok(!p.visited.has("finalize"));
  assert.equal(computePath([], false).current, "start");
});

test("underline: fragments skip citations and code, short bits are ignored", () => {
  assert.deepEqual(fragmentsOf("Use `Query` to limit length of the parameter [1]. Ok"), ["to limit length of the parameter", ]);
  assert.deepEqual(fragmentsOf("short"), []);
});

test("underline: wraps flagged text and leaves the rest", () => {
  const tree: any = { type: "root", children: [{ type: "paragraph", children: [
    { type: "text", value: "Use Query. This claim is bogus and wrong. Done" }, { type: "inlineCode", value: "x" }] }] };
  underlineTree(tree, ["This claim is bogus and wrong."]);
  const kids = tree.children[0].children;
  assert.deepEqual(kids.map((k: any) => k.type), ["text", "unsupported", "text", "inlineCode"]);
  assert.equal(kids[0].value, "Use Query. "); assert.equal(kids[1].children[0].value, "This claim is bogus and wrong.");
  assert.equal(kids[1].data.hName, "span"); assert.ok(Array.isArray(kids[1].data.hProperties.className)); assert.equal(kids[2].value, " Done");
  const untouched: any = { type: "root", children: [{ type: "paragraph", children: [{ type: "text", value: "nothing flagged here at all" }] }] };
  underlineTree(untouched, []); assert.equal(untouched.children[0].children.length, 1);
});
