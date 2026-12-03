// Single source for the published installer. Update this file, page.tsx facts
// and the guide checklist when a new build ships.
export const REPO = "https://github.com/Cata5/CataAI-Ultra";
export const RELEASE_VERSION = "0.1.3";
export const RELEASE_TAG = "desktop-v0.1.3";
export const RELEASE_URL = `${REPO}/releases/tag/${RELEASE_TAG}`;

// The artifact name inside the release differs from the build name because
// GitHub rewrites spaces to dots. The .sha256 file keeps the build name.
export const RELEASE_NAME = "NeuralFoundry_0.1.3_x64-setup.exe";
export const RELEASE_ASSET_NAME = "NeuralFoundry_0.1.3_x64-setup.exe";
export const RELEASE_SIZE_BYTES = 39990051;
export const RELEASE_SIZE_LABEL = "38.1 MB";
export const RELEASE_SHA256 =
  "aee50999a0f95ea7e6ec12f84abfd0202d4cbba56e7170a8b14752a1dd1c0214";
