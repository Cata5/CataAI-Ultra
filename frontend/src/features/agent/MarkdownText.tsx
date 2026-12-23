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

function renderInline(line: string, keyPrefix: string): React.ReactNode[] {
  // Split by inline code `...`, inline math $...$, and bold **...**
  const pattern = /(`[^`]+`|\*\*[^*]+\*\*|\$[^$\n]+\$)/g;
  const parts = line.split(pattern);
  return parts.map((part, idx) => {
    const key = `${keyPrefix}-${idx}`;
    if (part.startsWith("`") && part.endsWith("`") && part.length >= 2) {
      return (
        <code
          key={key}
          className="px-1.5 py-0.5 rounded bg-[var(--bg-elevated)] border border-[var(--border-subtle)] font-mono text-[12px] text-[var(--text-primary)]"
        >
          {part.slice(1, -1)}
        </code>
      );
    }
    if (part.startsWith("**") && part.endsWith("**") && part.length >= 4) {
      return (
        <strong key={key} className="font-semibold text-[var(--text-primary)]">
          {part.slice(2, -2)}
        </strong>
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

        const flushList = (keySuffix: number) => {
          if (listItems.length === 0) return;
          nodes.push(
            <ul key={`ul-${bIdx}-${keySuffix}`} className="list-disc pl-4 space-y-1">
              {listItems.map((item, li) => (
                <li key={li}>{renderInline(item, `li-${bIdx}-${keySuffix}-${li}`)}</li>
              ))}
            </ul>,
          );
          listItems = [];
        };

        lines.forEach((rawLine, lIdx) => {
          const trimmed = rawLine.trim();
          if (!trimmed) {
            flushList(lIdx);
            return;
          }
          const bulletMatch = trimmed.match(/^[-*•]\s+(.*)$/);
          if (bulletMatch) {
            listItems.push(bulletMatch[1]);
            return;
          }
          flushList(lIdx);
          const headingMatch = trimmed.match(/^(#{1,3})\s+(.*)$/);
          if (headingMatch) {
            nodes.push(
              <div key={`h-${bIdx}-${lIdx}`} className="font-semibold text-[13.5px] text-[var(--text-primary)] pt-1">
                {renderInline(headingMatch[2], `hi-${bIdx}-${lIdx}`)}
              </div>,
            );
            return;
          }
          nodes.push(
            <p key={`p-${bIdx}-${lIdx}`} className="whitespace-pre-wrap">
              {renderInline(rawLine, `pi-${bIdx}-${lIdx}`)}
            </p>,
          );
        });
        flushList(lines.length);
        return <React.Fragment key={`frag-${bIdx}`}>{nodes}</React.Fragment>;
      })}
    </div>
  );
};
