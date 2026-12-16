// Single source for the published installer. Update this file, page.tsx facts
// and the guide checklist when a new build ships.
export const REPO = "https://github.com/Cata5/CataAI-Ultra";
export const RELEASE_VERSION = "0.2.0-beta.1";
export const RELEASE_TAG = "desktop-v0.2.0-beta.1";
export const RELEASE_URL = `${REPO}/releases/tag/${RELEASE_TAG}`;

// The artifact name inside the release differs from the build name because
// GitHub rewrites spaces to dots. The .sha256 file keeps the build name.
export const RELEASE_NAME = "NeuralFoundry_0.2.0-beta.1_x64-setup.exe";
export const RELEASE_ASSET_NAME = "NeuralFoundry_0.2.0-beta.1_x64-setup.exe";
export const RELEASE_SIZE_BYTES = 39984968;
export const RELEASE_SIZE_LABEL = "Beta";
export const RELEASE_SHA256 =
  "c3bae172a0d25675b7c4ce094aecd8b89929aa7081f6d1c5e03d05b8eb29424c";
