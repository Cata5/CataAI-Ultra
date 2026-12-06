import "@testing-library/jest-dom/vitest";
import { cleanup } from "@testing-library/react";
import { afterEach } from "vitest";

// vitest runs without `globals: true`, so Testing Library's automatic
// afterEach cleanup never registers. Without this, each test renders on top of
// the previous one and getByText finds duplicates.
afterEach(() => {
  cleanup();
});
