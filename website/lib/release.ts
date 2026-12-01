// Single source for the published installer. Update this file, page.tsx facts
// and the guide checklist when a new build ships.
export const REPO = "https://github.com/Cata5/CataAI-Ultra";
export const RELEASE_VERSION = "0.1.1";
export const RELEASE_TAG = "desktop-v0.1.1";
export const RELEASE_URL = `${REPO}/releases/tag/${RELEASE_TAG}`;

// The artifact name inside the release differs from the build name because
// GitHub rewrites spaces to dots. The .sha256 file keeps the build name.
export const RELEASE_NAME = "LLM Maker_0.1.1_x64-setup.exe";
export const RELEASE_ASSET_NAME = "LLM.Maker_0.1.1_x64-setup.exe";
export const RELEASE_SIZE_BYTES = 37875655;
export const RELEASE_SIZE_LABEL = "36.1 MB";
export const RELEASE_SHA256 =
  "b4a76088eb3164dbf229f0b309bc58f444fc479993fe83ac8c0265b0dea82ab2";