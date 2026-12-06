import { describe, expect, it } from "vitest";
import {
  DEFAULT_STUDIO_MODE,
  STUDIO_MODE_STORAGE_KEY,
  countEntries,
  hiddenInEasy,
  isStudioMode,
  librarySectionsForMode,
  nextStudioMode,
  readStudioMode,
  writeStudioMode,
} from "./mode";

function memoryStorage(initial: Record<string, string> = {}) {
  const store = new Map<string, string>(Object.entries(initial));
  return {
    getItem: (key: string) => (store.has(key) ? (store.get(key) as string) : null),
    setItem: (key: string, value: string) => {
      store.set(key, String(value));
    },
    removeItem: (key: string) => {
      store.delete(key);
    },
    clear: () => store.clear(),
    key: (index: number) => Array.from(store.keys())[index] ?? null,
    get length() {
      return store.size;
    },
  } as Storage;
}

describe("studio mode", () => {
  it("is easy by default when nothing was stored", () => {
    expect(DEFAULT_STUDIO_MODE).toBe("easy");
    expect(readStudioMode(memoryStorage())).toBe("easy");
    expect(readStudioMode(null)).toBe("easy");
  });

  it("round-trips the stored choice", () => {
    const storage = memoryStorage();
    writeStudioMode("advanced", storage);
    expect(storage.getItem(STUDIO_MODE_STORAGE_KEY)).toBe("advanced");
    expect(readStudioMode(storage)).toBe("advanced");
    writeStudioMode("easy", storage);
    expect(readStudioMode(storage)).toBe("easy");
  });

  it("ignores stored values that are not a mode", () => {
    expect(readStudioMode(memoryStorage({ [STUDIO_MODE_STORAGE_KEY]: "expert" }))).toBe("easy");
    expect(readStudioMode(memoryStorage({ [STUDIO_MODE_STORAGE_KEY]: "" }))).toBe("easy");
    expect(isStudioMode("advanced")).toBe(true);
    expect(isStudioMode(undefined)).toBe(false);
  });

  it("survives a storage that throws", () => {
    const hostile = {
      getItem: () => {
        throw new Error("blocked");
      },
      setItem: () => {
        throw new Error("blocked");
      },
    } as unknown as Storage;
    expect(readStudioMode(hostile)).toBe("easy");
    expect(() => writeStudioMode("advanced", hostile)).not.toThrow();
  });

  it("toggles between the two positions", () => {
    expect(nextStudioMode("easy")).toBe("advanced");
    expect(nextStudioMode("advanced")).toBe("easy");
  });
});

describe("library sections", () => {
  const sections = [
    { id: "attention", items: [{ deployable: true }, { deployable: false }, { deployable: false }] },
    { id: "layers", items: [{ deployable: false }] },
    { id: "blocks", items: [{ deployable: true }] },
  ];

  it("lists the whole registry in Advanced", () => {
    expect(librarySectionsForMode(sections, "advanced")).toBe(sections);
    expect(countEntries(librarySectionsForMode(sections, "advanced"))).toBe(5);
  });

  it("keeps only trainable blocks and drops empty sections in Easy", () => {
    const easy = librarySectionsForMode(sections, "easy");
    expect(easy.map((section) => section.id)).toEqual(["attention", "blocks"]);
    expect(easy[0].items).toEqual([{ deployable: true }]);
    expect(countEntries(easy)).toBe(2);
  });

  it("does not mutate the sections it was given", () => {
    librarySectionsForMode(sections, "easy");
    expect(countEntries(sections)).toBe(5);
  });

  it("counts what Easy leaves out", () => {
    expect(hiddenInEasy(sections)).toBe(3);
    expect(hiddenInEasy([])).toBe(0);
  });
});
