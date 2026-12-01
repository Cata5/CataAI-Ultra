import type { Metadata } from "next";
import { ChangelogTabs } from "@/components/ChangelogTabs";
import { SiteRail } from "@/components/SiteRail";
import { experimentalChanges, releaseChanges } from "@/lib/changelog";
import { RELEASE_TAG, RELEASE_URL, REPO } from "@/lib/release";

export const metadata: Metadata = {
  title: "Changelog — NeuralFoundry",
  description:
    "Release and experimental change history for NeuralFoundry, sourced from the public GitHub repository.",
};

export default function ChangelogPage() {
  return (
    <div className="shell">
      <SiteRail page="changelog" />

      <main>
        <section className="wrap changelog-hero">
          <p className="kicker">Change log</p>
          <h1>Every change, both channels.</h1>
          <p className="lede">
            Release history follows <code>main</code>. Experimental lists only the
            commits that are not on <code>main</code> yet, so the two tabs never repeat
            the same change.
          </p>
          <p className="changelog-note">
            {releaseChanges.length} commits on <code>main</code> · tagged{" "}
            <a href={RELEASE_URL}>
              <code>{RELEASE_TAG}</code>
            </a>{" "}
            · {experimentalChanges.length} unreleased · sourced from <a href={REPO}>GitHub</a>.
          </p>
          <ChangelogTabs />
        </section>
      </main>
    </div>
  );
}
