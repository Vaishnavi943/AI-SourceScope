// Underline the sentences the grounding check flagged as unsupported, inside a rendered markdown answer.
// Implemented as a tiny remark plugin: it splits matching text nodes and wraps the match in a <span>.
// Matching is best-effort: the verifier quotes the sentence, but inline code / [n] markers split text nodes,
// so we underline the plain-text fragments of each sentence (>= 12 characters).

interface MdNode { type: string; value?: string; children?: MdNode[]; data?: Record<string, unknown> }

const CLASS = ["underline", "decoration-wavy", "decoration-amber-500", "underline-offset-4"];

export function fragmentsOf(sentence: string): string[] {
  return sentence.replace(/[*_]/g, "")
    .split(/\[\d+(?:\s*,\s*\d+)*\]|`[^`]*`/g)
    .map((s) => s.trim())
    .filter((s) => s.length >= 12);
}

function span(text: string): MdNode {
  return {
    type: "unsupported",
    data: { hName: "span", hProperties: { className: CLASS, title: "Not supported by the retrieved passages" } },
    children: [{ type: "text", value: text }],
  };
}

function splitText(value: string, frags: string[]): MdNode[] {
  const out: MdNode[] = [];
  let pos = 0;
  while (pos < value.length) {
    let best = -1, bestFrag = "";
    for (const f of frags) {
      const i = value.indexOf(f, pos);
      if (i >= 0 && (best < 0 || i < best || (i === best && f.length > bestFrag.length))) { best = i; bestFrag = f; }
    }
    if (best < 0) break;
    if (best > pos) out.push({ type: "text", value: value.slice(pos, best) });
    out.push(span(bestFrag));
    pos = best + bestFrag.length;
  }
  if (pos < value.length) out.push({ type: "text", value: value.slice(pos) });
  return out;
}

export function underlineTree(tree: MdNode, sentences: string[]): void {
  const frags = [...new Set(sentences.flatMap(fragmentsOf))];
  if (!frags.length) return;
  const walk = (node: MdNode) => {
    if (!node.children) return;
    const next: MdNode[] = [];
    for (const child of node.children) {
      if (child.type === "text" && child.value) next.push(...splitText(child.value, frags));
      else { walk(child); next.push(child); }
    }
    node.children = next;
  };
  walk(tree);
}

/** remark plugin factory: remarkPlugins={[underlinePlugin(sentences)]} */
export const underlinePlugin = (sentences: string[]) => () => (tree: MdNode) => underlineTree(tree, sentences);
