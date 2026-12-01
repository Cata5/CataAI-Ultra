import type { Metadata, Viewport } from "next";
import { Libre_Franklin, Source_Serif_4 } from "next/font/google";
import "./globals.css";

const sans = Libre_Franklin({
  subsets: ["latin"],
  weight: ["400", "500", "600", "700"],
  variable: "--font-sans",
  display: "swap",
});

const serif = Source_Serif_4({
  subsets: ["latin"],
  weight: ["400", "600"],
  variable: "--font-serif",
  display: "swap",
});

const themeScript = `(function () {
  try {
    var stored = localStorage.getItem("llmmaker-theme");
    var dark = stored
      ? stored === "dark"
      : window.matchMedia("(prefers-color-scheme: dark)").matches;
    document.documentElement.dataset.theme = dark ? "dark" : "light";
  } catch (_) {
    document.documentElement.dataset.theme = "light";
  }
})();`;

const basePath = process.env.NEXT_PUBLIC_BASE_PATH ?? "";
const siteRoot = (process.env.NEXT_PUBLIC_SITE_URL ?? "https://cata5.github.io").replace(
  /\/$/,
  ""
);
const siteBase = `${siteRoot}${basePath}/`;

export const metadata: Metadata = {
  metadataBase: new URL(siteBase),
  title: "NeuralFoundry — Build. Train. Evolve.",
  applicationName: "NeuralFoundry",
  description:
    "A local-first neural network and LLM training workstation with a visual architecture builder, a real training loop, and honest telemetry.",
  icons: {
    icon: [
      { url: `${basePath}/favicon.ico`, sizes: "any", type: "image/x-icon" },
      { url: `${basePath}/icon.png`, sizes: "512x512", type: "image/png" },
    ],
    apple: [{ url: `${basePath}/apple-icon.png`, sizes: "180x180", type: "image/png" }],
  },
  openGraph: {
    title: "NeuralFoundry — Build. Train. Evolve.",
    description:
      "Design architectures, train small language models on your own hardware, and inspect every result.",
    type: "website",
    images: [
      {
        url: "branding/neuralfoundry-og.png",
        width: 1200,
        height: 630,
        alt: "NeuralFoundry — Build. Train. Evolve.",
      },
    ],
  },
  twitter: {
    card: "summary_large_image",
    title: "NeuralFoundry — Build. Train. Evolve.",
    description:
      "Design architectures, train small language models on your own hardware, and inspect every result.",
    images: ["branding/neuralfoundry-og.png"],
  },
};

export const viewport: Viewport = {
  themeColor: "#0A0A10",
  colorScheme: "light dark",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html
      lang="en"
      className={`${sans.variable} ${serif.variable}`}
      data-theme="light"
      suppressHydrationWarning
    >
      <body>
        <script dangerouslySetInnerHTML={{ __html: themeScript }} />
        {children}
      </body>
    </html>
  );
}
