"use client";

import ReactMarkdown from "react-markdown";
import rehypeHighlight from "rehype-highlight";
import remarkGfm from "remark-gfm";

import { linkCitations } from "@/lib/citations";
import type { SourceChunk } from "@/lib/types";

interface Props {
  text: string;
  sources: SourceChunk[];
  streaming: boolean;
  onCite: (index: number) => void;
}

/** Answer as markdown (lists, tables, code with syntax highlighting); citations become badges. */
export function AnswerMarkdown({ text, sources, streaming, onCite }: Props) {
  return (
    <div className={`answer prose-chat ${streaming ? "is-streaming" : ""}`}>
      <ReactMarkdown
        remarkPlugins={[remarkGfm]}
        rehypePlugins={[rehypeHighlight]}
        components={{
          a({ href, children }) {
            const m = href?.match(/^#cite-(\d+)$/);
            if (m) {
              const n = Number(m[1]);
              return (
                <button
                  type="button"
                  onClick={() => onCite(n - 1)}
                  className="citation-badge"
                  title={`${sources[n - 1]?.source ?? ""} ${sources[n - 1]?.page ? "p." + sources[n - 1].page : sources[n - 1]?.chunk_id ?? ""}`}
                  aria-label={`Open source ${n}`}
                >
                  {n}
                </button>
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
