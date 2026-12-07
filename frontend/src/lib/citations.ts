import type { SourceChunk } from "./types";

// Citations written by the model: "(obd_codes.json, P0420)" or "(2017-F-150-Owners-Manual-English.pdf, p.325)"
const CITATION = /\(([^()\n]+?\.(?:pdf|json)),\s*(p\.\s?(\d+)|([PBCU][0-9A-F]{4}))\)/gi;

/** Index (0-based) of the source a citation refers to, or -1. */
function findSource(sources: SourceChunk[], file: string, page?: string, code?: string): number {
  return sources.findIndex((s) =>
    s.source.toLowerCase() === file.toLowerCase().trim() &&
    (code ? s.chunk_id.toUpperCase() === code.toUpperCase() : s.page === Number(page)),
  );
}

/**
 * Replace each citation by a markdown link "[n](#cite-n)", rendered as a clickable badge.
 * Unknown citations (not among the sources sent to the model) are kept as plain text.
 */
export function linkCitations(text: string, sources: SourceChunk[]): string {
  return text.replace(CITATION, (match, file: string, _ref: string, page?: string, code?: string) => {
    const i = findSource(sources, file, page, code);
    return i >= 0 ? ` [${i + 1}](#cite-${i + 1})` : match;
  });
}
