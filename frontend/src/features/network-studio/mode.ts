/**
 * Easy / Advanced is a view preference for the Block Library, and nothing else.
 *
 * Easy (the default) lists only the blocks that can be trained as a backbone
 * block, so a first network is built out of things the runtime can execute.
 * Advanced lists the whole registry: layers, stage-only modules and
 * preview-only components included.
 *
 * No other part of Network Studio reads this flag. The inspector, the canvas,
 * the config schema, stage parameters and residual control behave identically
 * in both modes; the mode is stored per browser and never travels with a
 * network.
 */

export type StudioMode = "easy" | "advanced";

export const STUDIO_MODE_STORAGE_KEY = "nf.studio.mode";
export const DEFAULT_STUDIO_MODE: StudioMode = "easy";

export function isStudioMode(value: unknown): value is StudioMode {
  return value === "easy" || value === "advanced";
}

export function nextStudioMode(mode: StudioMode): StudioMode {
  return mode === "advanced" ? "easy" : "advanced";
}

function browserStorage(): Storage | null {
  try {
    if (typeof window === "undefined" || !window.localStorage) return null;
    return window.localStorage;
  } catch {
    // Private-mode or blocked storage: fall back to the default rather than throw.
    return null;
  }
}

export function readStudioMode(storage: Storage | null = browserStorage()): StudioMode {
  if (!storage) return DEFAULT_STUDIO_MODE;
  try {
    const stored = storage.getItem(STUDIO_MODE_STORAGE_KEY);
    return isStudioMode(stored) ? stored : DEFAULT_STUDIO_MODE;
  } catch {
    return DEFAULT_STUDIO_MODE;
  }
}

export function writeStudioMode(
  mode: StudioMode,
  storage: Storage | null = browserStorage(),
): void {
  if (!storage) return;
  try {
    storage.setItem(STUDIO_MODE_STORAGE_KEY, mode);
  } catch {
    // A failed write must not break the editor; the switch just will not stick.
  }
}

interface LibraryEntry {
  deployable: boolean;
}

interface LibrarySection<T> {
  items: T[];
}

/**
 * The sections the Block Library shows in a mode. Advanced returns them
 * untouched; Easy keeps only entries the runtime can execute as a backbone
 * block and drops sections that end up empty.
 */
export function librarySectionsForMode<T extends LibraryEntry, S extends LibrarySection<T>>(
  sections: S[],
  mode: StudioMode,
): S[] {
  if (mode === "advanced") return sections;
  return sections
    .map((section) => ({ ...section, items: section.items.filter((item) => item.deployable) }) as S)
    .filter((section) => section.items.length > 0);
}

/** How many entries Easy mode keeps out of the library. */
export function hiddenInEasy<T extends LibraryEntry>(sections: LibrarySection<T>[]): number {
  return sections.reduce(
    (total, section) => total + section.items.filter((item) => !item.deployable).length,
    0,
  );
}

/** How many entries a section list contributes. */
export function countEntries<T>(sections: LibrarySection<T>[]): number {
  return sections.reduce((total, section) => total + section.items.length, 0);
}
