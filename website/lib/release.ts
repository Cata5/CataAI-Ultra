// Single source for the published installer. Update this file, page.tsx facts
// and the guide checklist when a new build ships.
export const REPO = "https://github.com/Cata5/CataAI-Ultra";
export const RELEASE_VERSION = "0.1.2";
export const RELEASE_TAG = "desktop-v0.1.2";
export const RELEASE_URL = `${REPO}/releases/tag/${RELEASE_TAG}`;

// The artifact name inside the release differs from the build name because
// GitHub rewrites spaces to dots. The .sha256 file keeps the build name.
export const RELEASE_NAME = "NeuralFoundry_0.1.2_x64-setup.exe";
export const RELEASE_ASSET_NAME = "NeuralFoundry_0.1.2_x64-setup.exe";
export const RELEASE_SIZE_BYTES = 38402216;
export const RELEASE_SIZE_LABEL = "36.6 MB";
export const RELEASE_SHA256 =
  "f0fa422b11ddfaeea0410e5b945201a8bec7e792ae0ceda7e939d50d4a6c2622";