# NeuralFoundry branding assets

Official visual identity for the NeuralFoundry desktop workstation, website and
repository. Keep this directory as the single source of truth; application and
site copies are generated from these files.

## Official source artwork

| Source | Use |
| --- | --- |
| `NeuralFoundry Futuristic Emblem.png` | Application logo, icons, favicons, installer/executable artwork |
| `NeuralFoundry_ Futuristic AI Branding.png` | README banner and social preview artwork |

The banner is used exactly as supplied. The emblem is the supplied artwork with
only a rounded alpha crop applied to create the transparent application icon. No
substitute logo, recoloring or hand-drawn vector was introduced.

## Files

| File | Description |
| --- | --- |
| `neuralfoundry-icon.png` | Master application icon, RGBA, 1090 x 1090 |
| `neuralfoundry-banner.png` | Master banner, 1672 x 941, exact copy of the official artwork |
| `neuralfoundry-icon.ico` | Windows icon with 16, 24, 32, 48, 64, 128 and 256 px frames |
| `neuralfoundry-icon.icns` | macOS icon with 16-1024 px representations |
| `neuralfoundry-apple-touch-icon.png` | 180 px opaque iOS home-screen icon |
| `neuralfoundry-icon-maskable-512.png` | 512 px maskable PWA icon on a dark plate |
| `neuralfoundry-og.png` | 1200 x 630 social preview crop of the banner |
| `png/neuralfoundry-*.png` | Square PNG exports from 16 to 1024 px |

## Transparency and icon construction

The supplied emblem is an RGB image without an alpha channel. The transparent
application icon was derived from that official artwork by applying a rounded
alpha mask and cropping to 1090 x 1090; the emblem itself was not redrawn. The
opaque touch icon and maskable icon keep a solid dark plate for platforms that
do not support transparency. Small sizes are resampled with antialiasing and
keep the transparent rounded edge, so they have no rectangular white corners.

No SVG is shipped. The source artwork is raster, and no exact vector recreation
was available, so a traced or approximate SVG was deliberately not created.

## Web and packaging copies

`frontend/public/branding/`, `frontend/src/app/{icon.png,apple-icon.png,favicon.ico}`,
`website/public/branding/`, `website/app/{icon.png,apple-icon.png,favicon.ico}`,
`website/public/favicon.ico`, and `src-tauri/icons/` are generated copies. Update
the masters in this directory first, then regenerate the copies; do not edit the
copies independently.

## Reuse

- Keep the aspect ratio and transparent edges intact.
- Use the icon at 16-32 px only where a compact mark is required; the banner is
  for README/social surfaces, not for square icon slots.
- Pair the mark with the name `NeuralFoundry`; the tagline is `Build. Train. Evolve.`
- Preserve clear space around the mark equal to roughly one quarter of its width.
- Do not place the transparent icon on a white rectangle or add a border.
