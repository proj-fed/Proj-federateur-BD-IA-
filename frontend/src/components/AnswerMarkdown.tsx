"use client";

import ReactMarkdown from "react-markdown";
import rehypeHighlight from "rehype-highlight";
import remarkGfm from "remark-gfm";

import { pct, relevance } from "@/lib/api";
import { linkCitations } from "@/lib/citations";
import type { SourceChunk } from "@/lib/types";

interface Props {
  text: string;
  sources: SourceChunk[];
  streaming: boolean;
  onCite: (index: number) => void;
}

/**
 * Answer as markdown (lists, tables, code blocks with syntax highlighting). Citations become
 * numbered badges: hovering shows the cited passage, clicking opens the source drawer.
 */
export function AnswerMarkdown({ text, sources, streaming, onCite }: Props) {
  return (
    <div className={`answer prose-chat ${streaming ? "is-streaming" : ""}`}>
      <ReactMarkdown
        remarkPlugins={[remarkGfm]}
        rehypePlugins={[rehypeHighlight]}
        components={{
          a({ href, children }) {
            const m = href?.match(/^#cite-(\d+)$/);
            const src = m ? sources[Number(m[1]) - 1] : undefined;
            if (m && src) {
              const n = Number(m[1]);
              return (
                <span className="citation">
                  <button type="button" onClick={() => onCite(n - 1)} className="citation-badge" aria-label={`Open source ${n}`}>
                    {n}
                  </button>
                  <span className="citation-preview" role="tooltip">
                    <span className="block font-medium">
                      {src.source} · {src.page ? `p.${src.page}` : src.chunk_id} · relevance {pct(relevance(src.rerank_score))}
                    </span>
                    <span className="mt-1 block">{src.text.slice(0, 280)}{src.text.length > 280 ? "…" : ""}</span>
                  </span>
                </span>
              );
            }
            return <a href={href} target="_blank" rel="noreferrer">{children}</a>;
          },
        }}
      >
        {linkCitations(text, sources)}
      </ReactMarkdown>
    </div>
  );
}
