import { useState } from "react";
import licences from "virtual:licences";
import { Logo } from "../../components/Logo";
import { SettingsPage } from "../../components/settings/SettingsPage";
import { ComingSoonBadge, SettingsRow, SettingsSection } from "../../components/settings/SettingsRows";
import { usePublicConfig } from "../../lib/publicMode";
import { APP_NAME, APP_VERSION, AUDIO_ENGINE } from "../../lib/appInfo";

const KIND_LABEL: Record<string, string> = { app: "App", server: "Audio server", build: "Build tools", font: "Fonts (PDF export)" };

/** Models, sounds and fonts that aren't packages, so the generated list can't see them. Attribution is required for some (PANNs CC BY). */
const CREDITS = [
  { name: "PANNs (talking vs singing filter)", by: "Kong, Cao, Iqbal, Wang, Wang & Plumbley, 2020", licence: "MIT · weights CC BY 4.0", url: "https://github.com/qiuqiangkong/audioset_tagging_cnn" },
  { name: "Basic Pitch (melody notes)", by: "Spotify", licence: "Apache-2.0", url: "https://github.com/spotify/basic-pitch" },
  { name: "Demucs htdemucs (stems)", by: "Alexandre Défossez, Meta AI", licence: "MIT", url: "https://github.com/facebookresearch/demucs" },
  { name: "Whisper (lyrics)", by: "OpenAI", licence: "MIT", url: "https://github.com/openai/whisper" },
  { name: "BTC chord recognition", by: "Park et al., ISMIR 2019", licence: "MIT (code)", url: "https://github.com/jayg996/BTC-ISMIR19" },
  { name: "FluidR3 Mono GM soundfont", by: "Frank Wen; mono version by Michael Cowgill", licence: "MIT", url: "/sounds/FluidR3Mono_License.md" },
  { name: "Bravura music font", by: "Steinberg Media Technologies", licence: "OFL-1.1", url: "/font/Bravura-OFL.txt" },
];

export function About() {
  const [showLicences, setShowLicences] = useState(false);
  const { publicMode } = usePublicConfig();
  const groups = (["app", "server", "font", "build"] as const).map((kind) => ({ kind, items: licences.filter((l) => l.kind === kind) })).filter((g) => g.items.length);

  return (
    <SettingsPage title="About">
      <div className="flex flex-col items-center py-4 text-center">
        <Logo size={64} withText={false} />
        <h2 className="mt-4 font-heading text-2xl font-bold text-[var(--color-ns-text)]">{APP_NAME}</h2>
        <p className="mt-1 text-[0.875rem] text-[var(--color-ns-muted)]">AI that hears your stems.</p>
      </div>

      <SettingsSection>
        <SettingsRow label="Version" value={APP_VERSION} plain />
        <SettingsRow label="Audio engine" value={AUDIO_ENGINE} plain />
      </SettingsSection>

      <SettingsSection title="Legal">
        {publicMode ? (
          <>
            <SettingsRow label="Terms of use" to="/terms" />
            <SettingsRow label="Privacy policy" to="/privacy" />
            <SettingsRow label="Copyright complaints" to="/copyright" />
          </>
        ) : (
          <>
            <SettingsRow label="Terms of use" disabled badge={<ComingSoonBadge />} />
            <SettingsRow label="Privacy policy" disabled badge={<ComingSoonBadge />} />
          </>
        )}
        <SettingsRow label="Open-source licences" value={`${licences.length + CREDITS.length} credits`} onClick={() => setShowLicences((v) => !v)} />
      </SettingsSection>

      {showLicences && (
        <div className="space-y-4" id="licences">
          <SettingsSection title="AI models, sounds and fonts">
            {CREDITS.map((c) => (
              <a
                key={c.name}
                href={c.url}
                target="_blank"
                rel="noreferrer"
                className="flex items-center gap-3 px-4 py-2.5 text-[0.8125rem] hover:bg-[var(--color-ns-raised)]"
              >
                <span className="min-w-0 flex-1">
                  <span className="block truncate font-medium text-[var(--color-ns-text)]">{c.name}</span>
                  <span className="block truncate text-[0.75rem] text-[var(--color-ns-dim)]">{c.by}</span>
                </span>
                <span className="w-40 truncate text-right text-[var(--color-ns-muted)]">{c.licence}</span>
              </a>
            ))}
          </SettingsSection>
          {groups.map((g) => (
            <SettingsSection key={g.kind} title={KIND_LABEL[g.kind]}>
              {g.items.map((l) => (
                <div key={`${l.kind}-${l.name}`} className="flex items-center gap-3 px-4 py-2.5 text-[0.8125rem]">
                  <span className="min-w-0 flex-1 truncate font-medium text-[var(--color-ns-text)]">{l.name}</span>
                  {l.version && <span className="font-mono text-[0.75rem] text-[var(--color-ns-dim)]">{l.version}</span>}
                  <span className="w-28 truncate text-right text-[var(--color-ns-muted)]">{l.licence}</span>
                </div>
              ))}
            </SettingsSection>
          ))}
        </div>
      )}

      <p className="pt-4 text-center text-[0.7812rem] text-[var(--color-ns-dim)]">Made for musicians in Goa, India. © 2026 Wilsify AI</p>
    </SettingsPage>
  );
}
