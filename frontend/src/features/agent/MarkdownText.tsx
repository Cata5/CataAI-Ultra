"use client";

import React from "react";
import katex from "katex";

interface MarkdownTextProps {
  text: string;
}

function renderKatex(expr: string, displayMode: boolean): string {
  try {
    return katex.renderToString(expr.trim(), {
      displayMode,
      throwOnError: false,
      strict: false,
    });
  } catch {
    return expr;
  }
}

function renderInline(line: string, keyPrefix: string, depth = 0): React.ReactNode[] {
  // Split by inline code `...`, markdown links [label](url), inline math $...$, bold **...**, italic *...*
  const pattern = /(`[^`]+`|\[[^\]]+\]\(https?:\/\/[^\s)]+\)|\*\*[^*]+\*\*|\$[^$\n]+\$|\*(?!\s)[^*\n]+(?<!\s)\*)/g;
  const parts = line.split(pattern);
  return parts.map((part, idx) => {
    const key = `${keyPrefix}-${idx}`;
    if (part.startsWith("`") && part.endsWith("`") && part.length >= 2) {
      return (
        <code
          key={key}
          className="px-1.5 py-0.5 rounded bg-[var(--bg-elevated)] border border-[var(--border-subtle)] font-mono text-[11.5px] text-[var(--text-primary)]"
        >
          {part.slice(1, -1)}
        </code>
      );
    }
    if (part.startsWith("[") && part.includes("](") && part.endsWith(")")) {
      const m = part.match(/^\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)$/);
      if (m) {
        return (
          <a
            key={key}
            href={m[2]}
            target="_blank"
            rel="noopener noreferrer"
            className="text-[var(--accent)] underline underline-offset-2 hover:opacity-85"
          >
            {m[1]}
          </a>
        );
      }
    }
    if (part.startsWith("**") && part.endsWith("**") && part.length >= 4) {
      const inner = part.slice(2, -2);
      return (
        <strong key={key} className="font-semibold text-[var(--text-primary)]">
          {depth < 2 ? renderInline(inner, `${key}-b`, depth + 1) : inner}
        </strong>
      );
    }
    if (part.startsWith("*") && part.endsWith("*") && part.length >= 3 && !part.startsWith("**")) {
      const inner = part.slice(1, -1);
      return (
        <em key={key} className="italic text-[var(--text-primary)]">
          {depth < 2 ? renderInline(inner, `${key}-i`, depth + 1) : inner}
        </em>
      );
    }
    if (part.startsWith("$") && part.endsWith("$") && part.length >= 3) {
      const html = renderKatex(part.slice(1, -1), false);
      return (
        <span
          key={key}
          className="inline-block align-middle mx-0.5"
          dangerouslySetInnerHTML={{ __html: html }}
        />
      );
    }
    return <React.Fragment key={key}>{part}</React.Fragment>;
  });
}

function isTableRow(line: string): boolean {
  const t = line.trim();
  return t.startsWith("|") && t.endsWith("|") && t.length >= 3 && t.slice(1, -1).includes("|");
}

function isTableSeparator(line: string): boolean {
  const t = line.trim();
  if (!t.startsWith("|") || !t.endsWith("|")) return false;
  const cells = t.slice(1, -1).split("|").map((c) => c.trim());
  return cells.length >= 2 && cells.every((c) => /^:?-{2,}:?$/.test(c));
}

function splitTableRow(line: string): string[] {
  return line
    .trim()
    .slice(1, -1)
    .split("|")
    .map((c) => c.trim());
}

export const MarkdownText: React.FC<MarkdownTextProps> = ({ text }) => {
  // Split fenced code blocks ```...``` and display math $$...$$ first
  const blocks = text.split(/(```[\s\S]*?```|\$\$[\s\S]*?\$\$)/g);

  return (
    <div className="space-y-2 text-[13px] leading-relaxed text-[var(--text-primary)] break-words">
      {blocks.map((block, bIdx) => {
        if (!block) return null;
        if (block.startsWith("```") && block.endsWith("```")) {
          const inner = block.slice(3, -3).replace(/^[a-zA-Z0-9_-]+\n/, "");
          return (
            <pre
              key={`b-${bIdx}`}
              className="p-2.5 rounded-lg bg-[var(--bg-base)] border border-[var(--border-default)] overflow-x-auto font-mono text-[11.5px] leading-snug text-[var(--text-primary)]"
            >
              <code>{inner.trimEnd()}</code>
            </pre>
          );
        }
        if (block.startsWith("$$") && block.endsWith("$$")) {
          const html = renderKatex(block.slice(2, -2), true);
          return (
            <div
              key={`b-${bIdx}`}
              className="py-1 overflow-x-auto"
              dangerouslySetInnerHTML={{ __html: html }}
            />
          );
        }

        const lines = block.split("\n");
        const nodes: React.ReactNode[] = [];
        let listItems: string[] = [];
        let listOrdered = false;

        const flushList = (keySuffix: number) => {
          if (listItems.length === 0) return;
          const ListTag = listOrdered ? "ol" : "ul";
          nodes.push(
            <ListTag
              key={`list-${bIdx}-${keySuffix}`}
              className={listOrdered ? "list-decimal pl-4 space-y-1" : "list-disc pl-4 space-y-1"}
            >
              {listItems.map((item, li) => (
                <li key={li}>{renderInline(item, `li-${bIdx}-${keySuffix}-${li}`)}</li>
              ))}
            </ListTag>,
          );
          listItems = [];
        };

        let i = 0;
        while (i < lines.length) {
          const rawLine = lines[i];
          const trimmed = rawLine.trim();

          if (!trimmed) {
            flushList(i);
            i += 1;
            continue;
          }

          // Detect markdown tables (allowing blank lines between header/separator/rows)
          if (isTableRow(trimmed)) {
            let sepIdx = i + 1;
            while (sepIdx < lines.length && !lines[sepIdx].trim()) {
              sepIdx += 1;
            }
            if (sepIdx < lines.length && isTableSeparator(lines[sepIdx])) {
              flushList(i);
              const headers = splitTableRow(trimmed);
              const bodyRows: string[][] = [];
              let j = sepIdx + 1;
              while (j < lines.length) {
                const candidate = lines[j].trim();
                if (!candidate) {
                  // Peek ahead: if next non-empty line is also a table row, keep consuming
                  let peek = j + 1;
                  while (peek < lines.length && !lines[peek].trim()) peek += 1;
                  if (peek < lines.length && isTableRow(lines[peek]) && !isTableSeparator(lines[peek])) {
                    j = peek;
                    continue;
                  }
                  break;
                }
                if (!isTableRow(candidate) || isTableSeparator(candidate)) break;
                bodyRows.push(splitTableRow(candidate));
                j += 1;
              }
              nodes.push(
                <div
                  key={`tbl-${bIdx}-${i}`}
                  className="overflow-x-auto rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-base)]/60"
                >
                  <table className="w-full text-left border-collapse text-[12px]">
                    <thead>
                      <tr className="bg-[var(--bg-elevated)] border-b border-[var(--border-subtle)]">
                        {headers.map((h, hi) => (
                          <th
                            key={hi}
                            className="px-2.5 py-1.5 font-semibold text-[var(--text-primary)] whitespace-nowrap"
                          >
                            {renderInline(h, `th-${bIdx}-${i}-${hi}`)}
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[var(--border-subtle)]">
                      {bodyRows.map((row, ri) => (
                        <tr key={ri} className="hover:bg-[var(--bg-hover)]/40">
                          {headers.map((_, ci) => (
                            <td
                              key={ci}
                              className="px-2.5 py-1.5 text-[var(--text-secondary)] align-top"
                            >
                              {renderInline(row[ci] ?? "", `td-${bIdx}-${i}-${ri}-${ci}`)}
                            </td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>,
              );
              i = j;
              continue;
            }
          }

          if (/^[-*_]{3,}$/.test(trimmed)) {
            flushList(i);
            nodes.push(<hr key={`hr-${bIdx}-${i}`} className="border-[var(--border-subtle)] my-1.5" />);
            i += 1;
            continue;
          }

          const bulletMatch = trimmed.match(/^[-*•]\s+(.*)$/);
          if (bulletMatch) {
            if (listItems.length > 0 && listOrdered) flushList(i);
            listOrdered = false;
            listItems.push(bulletMatch[1]);
            i += 1;
            continue;
          }

          const orderedMatch = trimmed.match(/^\d+[.)]\s+(.*)$/);
          if (orderedMatch) {
            if (listItems.length > 0 && !listOrdered) flushList(i);
            listOrdered = true;
            listItems.push(orderedMatch[1]);
            i += 1;
            continue;
          }

          flushList(i);
          const headingMatch = trimmed.match(/^(#{1,4})\s+(.*)$/);
          if (headingMatch) {
            nodes.push(
              <div key={`h-${bIdx}-${i}`} className="font-semibold text-[13.5px] text-[var(--text-primary)] pt-1">
                {renderInline(headingMatch[2], `hi-${bIdx}-${i}`)}
              </div>,
            );
            i += 1;
            continue;
          }

          nodes.push(
            <p key={`p-${bIdx}-${i}`} className="whitespace-pre-wrap">
              {renderInline(rawLine, `pi-${bIdx}-${i}`)}
            </p>,
          );
          i += 1;
        }
        flushList(lines.length);
        return <React.Fragment key={`frag-${bIdx}`}>{nodes}</React.Fragment>;
      })}
    </div>
  );
};
