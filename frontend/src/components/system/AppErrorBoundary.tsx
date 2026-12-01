"use client";

import React from "react";
import { AlertTriangle, Copy, RefreshCw } from "lucide-react";

interface State {
  error: Error | null;
  copied: boolean;
}

/**
 * Last-resort boundary: a render crash used to leave an empty black window.
 */
export class AppErrorBoundary extends React.Component<{ children: React.ReactNode }, State> {
  state: State = { error: null, copied: false };

  static getDerivedStateFromError(error: Error): Partial<State> {
    return { error };
  }

  componentDidCatch(error: Error, info: React.ErrorInfo) {
    console.error("Unhandled UI error", error, info);
  }

  private copy = async () => {
    const text = [this.state.error?.message, this.state.error?.stack].filter(Boolean).join("\n\n");
    try {
      await navigator.clipboard.writeText(text);
      this.setState({ copied: true });
    } catch {
      // Clipboard can be unavailable in the WebView; the message stays visible.
    }
  };

  render() {
    if (!this.state.error) return this.props.children;
    return (
      <div className="h-screen w-screen flex items-center justify-center p-6 bg-[#141414] text-[#F2F2F2] font-mono">
        <div className="w-full max-w-2xl rounded-lg border border-[#333333] bg-[#202020] p-5 space-y-3">
          <div className="flex items-center gap-2 text-[#F87171]">
            <AlertTriangle className="w-4 h-4" />
            <h1 className="text-xs font-semibold uppercase tracking-wider">The interface hit an error</h1>
          </div>
          <p className="text-[11px] text-[#A3A3A3]">
            The desktop shell is still running. Reload the interface; your runs and checkpoints are safe on disk.
          </p>
          <pre className="max-h-48 overflow-auto rounded border border-[#333333] bg-[#141414] p-2 text-[10px] text-[#D4D4D4] whitespace-pre-wrap">
            {this.state.error.message}
          </pre>
          <div className="flex items-center gap-2">
            <button
              onClick={() => window.location.reload()}
              className="px-2.5 py-1.5 rounded border border-[#525252] bg-[#2A2A2A] text-[11px] flex items-center gap-1.5"
            >
              <RefreshCw className="w-3.5 h-3.5" /> Reload interface
            </button>
            <button
              onClick={this.copy}
              className="px-2.5 py-1.5 rounded border border-[#333333] bg-[#1B1B1B] text-[11px] flex items-center gap-1.5"
            >
              <Copy className="w-3.5 h-3.5" /> {this.state.copied ? "Copied" : "Copy error"}
            </button>
          </div>
        </div>
      </div>
    );
  }
}
