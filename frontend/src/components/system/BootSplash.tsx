"use client";

import { useEffect } from "react";

/**
 * The exported HTML paints #boot-splash before React. Remove it only after the
 * app has hydrated so a slow first paint never shows an empty window.
 */
export function BootSplash() {
  useEffect(() => {
    const splash = document.getElementById("boot-splash");
    if (!splash) return;
    const frame = requestAnimationFrame(() => splash.classList.add("boot-splash-hidden"));
    return () => cancelAnimationFrame(frame);
  }, []);
  return null;
}
