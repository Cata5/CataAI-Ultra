// Single source for the published installer. Update this file, page.tsx facts
// and the guide checklist when a new build ships.
export const REPO = "https://github.com/Cata5/CataAI-Ultra";
export const RELEASE_VERSION = "0.1.0";
export const RELEASE_TAG = "desktop-v0.1.0";
export const RELEASE_URL = `${REPO}/releases/tag/${RELEASE_TAG}`;

// The artifact name inside the release differs from the build name because
// GitHub rewrites spaces to dots. The .sha256 file keeps the build name.
export const RELEASE_NAME = "LLM Maker_0.1.0_x64-setup.exe";
export const RELEASE_ASSET_NAME = "LLM.Maker_0.1.0_x64-setup.exe";
export const RELEASE_SIZE_BYTES = 37849536;
export const RELEASE_SIZE_LABEL = "36.1 MB";
export const RELEASE_SHA256 =
  "ad2ce787a3bc7b8b2e426cef281c00151f2938e28f2f362b9d8c0f5893de33c5";