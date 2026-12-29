import type { ReactNode } from "react";
import { Link } from "react-router-dom";
import { Logo } from "../../components/Logo";

/** Shell for the public legal pages. They open without signing in. */
export function LegalPage({ title, children }: { title: string; children: ReactNode }) {
  return (
    <div className="ns-scope min-h-[100dvh] bg-[var(--color-ns-bg)] px-4 py-8 text-[var(--color-ns-text)] sm:py-12">
      <main className="mx-auto max-w-2xl">
        <Link to="/" aria-label="Wilsify AI home" className="inline-block">
          <Logo size={36} />
        </Link>
        <p role="note" className="mt-6 rounded-xl border border-[var(--color-ns-amber)]/40 bg-[var(--color-ns-amber)]/10 px-4 py-3 text-sm font-semibold">
          Draft, for lawyer review. This text is not final and is not legal advice.
        </p>
        <h1 className="mt-6 font-heading text-2xl font-bold sm:text-3xl">{title}</h1>
        <div className="mt-4 space-y-6 text-sm leading-relaxed text-[var(--color-ns-muted)] [&_h2]:font-heading [&_h2]:text-base [&_h2]:font-bold [&_h2]:text-[var(--color-ns-text)] [&_li]:mt-1 [&_ul]:mt-2 [&_ul]:list-disc [&_ul]:pl-5">
          {children}
        </div>
        <nav aria-label="Legal pages" className="mt-10 flex flex-wrap gap-4 border-t border-[var(--color-ns-border)] pt-4 text-sm">
          <Link to="/terms" className="underline">Terms of use</Link>
          <Link to="/privacy" className="underline">Privacy policy</Link>
          <Link to="/copyright" className="underline">Copyright complaints</Link>
        </nav>
      </main>
    </div>
  );
}

/** Something a person has to fill in or decide before launch. */
export function ToFill({ children }: { children: ReactNode }) {
  return <mark className="rounded bg-[var(--color-ns-amber)]/20 px-1 font-semibold text-[var(--color-ns-text)]">[{children}]</mark>;
}
