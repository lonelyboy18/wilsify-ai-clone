import { flushSync } from "react-dom";
import { useCallback, useEffect, useLayoutEffect, useRef, useState, useSyncExternalStore } from "react";
import type { MouseEvent, ReactNode, RefObject } from "react";
import { Link, useLocation, useNavigate } from "react-router-dom";
import { Logo } from "./Logo";
import { PageTransition } from "./Motion";

const CHORD_SYMBOL = /^[A-G][#b♯♭]?(?:maj|min|dim|aug|sus|add|m|M|\+|°|ø|\d|b|#|♭|♯)*(?:\/[A-G][#b♯♭]?)?$/;
import { getLibrary, LIBRARY_CHANGED_EVENT } from "../lib/library";
import { clearSyncError, getLastSyncError, subscribeSyncError } from "../lib/cloudSync";
import { firstNameOf, initialsOf, profileSubtitle } from "../lib/settings/profile";
import { useSettings } from "../lib/settings/settingsContext";
import { useAuth } from "../lib/auth";
import { SettingsSheet } from "./settings/SettingsSheet";

interface NavItem {
  to: string;
  label: string;
  icon?: ReactNode;
}

function icon(path: ReactNode, size = 18) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" fill="none" className="flex-shrink-0" aria-hidden="true">
      {path}
    </svg>
  );
}

const ICONS = {
  home: (
    <path
      d="M4 10.5 12 4l8 6.5V19a1.5 1.5 0 0 1-1.5 1.5H15v-5.5h-6v5.5H5.5A1.5 1.5 0 0 1 4 19v-8.5Z"
      stroke="currentColor"
      strokeWidth="1.8"
      strokeLinejoin="round"
    />
  ),
  analysis: <path d="M4 18v-4m5 4V8m5 10v-7m5 7V5" stroke="currentColor" strokeWidth="2" strokeLinecap="round" />,
  practice: <polygon points="7 4.5 19 12 7 19.5 7 4.5" stroke="currentColor" strokeWidth="1.8" strokeLinejoin="round" />,
  settings: (
    <>
      <circle cx="12" cy="12" r="3" stroke="currentColor" strokeWidth="1.8" />
      <path
        d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 1 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06A1.65 1.65 0 0 0 4.68 15a1.65 1.65 0 0 0-1.51-1H3a2 2 0 1 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06A1.65 1.65 0 0 0 9 4.68a1.65 1.65 0 0 0 1-1.51V3a2 2 0 1 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06A1.65 1.65 0 0 0 19.4 9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 1 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1Z"
        stroke="currentColor"
        strokeWidth="1.6"
      />
    </>
  ),
  plus: <path d="M12 5v14M5 12h14" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" />,
  more: (
    <>
      <circle cx="6" cy="12" r="1.6" fill="currentColor" />
      <circle cx="12" cy="12" r="1.6" fill="currentColor" />
      <circle cx="18" cy="12" r="1.6" fill="currentColor" />
    </>
  ),
  bell: (
    <path
      d="M6 16V11a6 6 0 1 1 12 0v5l1.5 2h-15L6 16Zm4 4a2 2 0 0 0 4 0"
      stroke="currentColor"
      strokeWidth="1.8"
      strokeLinecap="round"
      strokeLinejoin="round"
    />
  ),
  chevronDown: <path d="m6 9 6 6 6-6" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />,
  search: (
    <>
      <circle cx="11" cy="11" r="7" stroke="currentColor" strokeWidth="2" />
      <path d="m20 20-3-3" stroke="currentColor" strokeWidth="2" strokeLinecap="round" />
    </>
  ),
};

const MAIN_NAV: NavItem[] = [
  { to: "/studio", label: "Home" },
  { to: "/analysis", label: "Song analysis" },
  { to: "/stems", label: "Stem splitter" },
  { to: "/sheet", label: "Sheet music" },
  { to: "/practice", label: "Practice" },
  { to: "/tuner", label: "Tuner" },
  { to: "/chords", label: "Chord library" },
  { to: "/assistant", label: "AI tutor" },
  { to: "/library", label: "My songs" },
];

const MORE_NAV: NavItem[] = [
  { to: "/timeline", label: "Live timeline" },
  { to: "/song/current", label: "Chord sheet" },
  { to: "/dashboard", label: "Progress" },
  { to: "/community", label: "Community" },
  { to: "/tools", label: "All tools" },
  { to: "/settings", label: "Settings" },
];

const SECTION_META: Record<string, { title: string; subtitle: string }> = {
  "/studio": { title: "", subtitle: "" },
  "/analysis": { title: "Song analysis", subtitle: "Chord timeline, chord & lyric sheet, and export — everything from one analysis." },
  "/song/current": { title: "Chord sheet", subtitle: "Synced chord timeline and lyrics." },
  "/sheet": { title: "Sheet music", subtitle: "Turn a song into sheet music you can play, transpose and export." },
  "/stems": { title: "Stem splitter", subtitle: "Split a song into the layers detected in it — vocals, drums, bass and more." },
  "/library": { title: "My songs", subtitle: "Saved analyses keep their chords, tab and stems together." },
  "/community": { title: "Community", subtitle: "Community features are coming soon." },
  "/tools": { title: "Tools", subtitle: "Six tools, one library — see exactly what each one does." },
  "/upload": { title: "Upload & Analyze", subtitle: "Upload a song or video and Wilsify AI will analyze the real audio." },
  "/practice": { title: "Practice Mode", subtitle: "Practice along at your own speed, with live accuracy tracking." },
  "/assistant": { title: "", subtitle: "" },
  "/tuner": { title: "Tuner", subtitle: "Tune guitars, bass, folk and orchestral strings, harp — or any note." },
  "/chords": { title: "Chord library", subtitle: "Browse chords for guitar, bass, ukulele, keys, harp and more." },
  "/dashboard": { title: "Progress", subtitle: "Your practice history, streaks and weak chords." },
};

export function isActiveItem(pathname: string, itemTo: string): boolean {
  if (pathname === itemTo) return true;
  if (itemTo === "/studio" && pathname === "/") return true;
  if (itemTo === "/song/current" && pathname.startsWith("/song/")) return true;
  return false;
}

function greeting(): string {
  const hour = new Date().getHours();
  if (hour < 5) return "Up late";
  if (hour < 12) return "Good morning";
  if (hour < 18) return "Good afternoon";
  return "Good evening";
}

function useDismiss(ref: RefObject<HTMLElement | null>, open: boolean, close: () => void) {
  useEffect(() => {
    if (!open) return;
    const onPointer = (e: PointerEvent) => {
      if (ref.current && !ref.current.contains(e.target as Node)) close();
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") close();
    };
    document.addEventListener("pointerdown", onPointer);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("pointerdown", onPointer);
      document.removeEventListener("keydown", onKey);
    };
  }, [ref, open, close]);
}

function NavRow({
  item,
  active,
  badge,
  quiet = false,
  onNavigate,
}: {
  item: NavItem;
  active: boolean;
  badge?: number;
  /** The second list: smaller, so the main tools stand out. */
  quiet?: boolean;
  onNavigate?: () => void;
}) {
  return (
    <Link
      to={item.to}
      onClick={onNavigate}
      aria-current={active ? "page" : undefined}
      className={`nav-row motion-press relative flex items-center justify-between gap-2 rounded-xl px-3 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--color-ns-purple-light)] ${
        quiet ? "min-h-[34px] text-[0.8125rem]" : "min-h-[42px] text-[0.9375rem]"
      } ${
        active
          ? "font-bold text-[var(--nav-active-fg)]"
          : "font-semibold text-[var(--color-ns-muted)] hover:bg-[var(--color-ns-raised)] hover:text-[var(--color-ns-text)]"
      }`}
    >
      <span className="truncate">{item.label}</span>
      {item.to === "/community" && <span className="shrink-0 text-[0.6875rem] font-semibold text-[var(--color-ns-dim)]">Soon</span>}
      {badge !== undefined && badge > 0 && <span className="shrink-0 text-[0.8125rem] font-bold tabular-nums">{badge}</span>}
    </Link>
  );
}

/** The theme on screen, and a setter that opens the new theme as a circle from `from`, where the browser can. */
function useThemeSwitch() {
  const { resolvedTheme, update, reduceMotion } = useSettings();
  function setTheme(next: "light" | "dark", from: HTMLElement) {
    const apply = () => update("app", { appearance: next });
    if (reduceMotion || typeof document.startViewTransition !== "function") apply();
    else {
      const box = from.getBoundingClientRect();
      const root = document.documentElement.style;
      root.setProperty("--reveal-x", `${box.left + box.width / 2}px`);
      root.setProperty("--reveal-y", `${box.top + box.height / 2}px`);
      document.startViewTransition(() => flushSync(apply));
    }
  }
  return { theme: resolvedTheme, setTheme };
}

function SidebarContent({
  pathname,
  libraryCount,
  name,
  subtitle,
  avatar,
  onNavigate,
}: {
  pathname: string;
  libraryCount: number;
  name: string;
  subtitle: string;
  avatar: string | null;
  onNavigate?: () => void;
}) {
  const list = useRef<HTMLDivElement>(null);
  const pill = useRef<HTMLSpanElement>(null);

  // One highlight that slides to the page you are on.
  useLayoutEffect(() => {
    const place = () => {
      const row = list.current?.querySelector<HTMLElement>('[aria-current="page"]');
      const el = pill.current;
      if (!el) return;
      el.style.opacity = row ? "1" : "0";
      if (!row) return;
      el.style.transform = `translateY(${row.offsetTop}px)`;
      el.style.height = `${row.offsetHeight}px`;
    };
    place();
    window.addEventListener("resize", place);
    return () => window.removeEventListener("resize", place);
  }, [pathname]);

  return (
    <div className="flex min-h-0 flex-1 flex-col">
      <nav aria-label="Main" className="-mx-1 min-h-0 flex-1 overflow-y-auto px-1 pb-3">
       <div ref={list} className="relative">
        <span ref={pill} aria-hidden="true" className="nav-pill absolute inset-x-0 top-0 rounded-xl bg-[var(--nav-active-bg)]" />
        <div className="flex flex-col gap-0.5">
          {MAIN_NAV.map((item) => (
            <NavRow
              key={item.to}
              item={item}
              active={isActiveItem(pathname, item.to)}
              badge={item.to === "/library" ? libraryCount : undefined}
              onNavigate={onNavigate}
            />
          ))}
        </div>
        <div className="mt-3 flex flex-col border-t border-[var(--color-ns-border)] pt-3">
          {MORE_NAV.map((item) => (
            <NavRow key={item.to} item={item} active={isActiveItem(pathname, item.to)} quiet onNavigate={onNavigate} />
          ))}
        </div>
       </div>
      </nav>

      <div className="flex-shrink-0 pt-3">
        <Link to="/upload" onClick={onNavigate} className="ns-btn-primary motion-press min-h-[48px] w-full text-[0.9375rem]">
          Analyze a Song
        </Link>
        <Link
          to="/settings/profile"
          onClick={onNavigate}
          className="mt-2 flex items-center gap-2.5 rounded-xl p-2 transition-colors hover:bg-[var(--color-ns-raised)]"
        >
          <span className="flex h-9 w-9 flex-shrink-0 items-center justify-center overflow-hidden rounded-full bg-[var(--nav-active-bg)] text-xs font-bold text-[var(--nav-active-fg)]">
            <AvatarContent name={name} avatar={avatar} />
          </span>
          <span className="min-w-0 flex-1">
            <span className="block truncate text-[0.8125rem] font-bold text-[var(--color-ns-text)]">{name || "Musician"}</span>
            <span className="block truncate text-xs text-[var(--color-ns-dim)]">{subtitle}</span>
          </span>
        </Link>
      </div>
    </div>
  );
}

function BottomLink({ item, pathname }: { item: NavItem; pathname: string }) {
  const active = isActiveItem(pathname, item.to);
  return (
    <Link
      to={item.to}
      aria-current={active ? "page" : undefined}
      className={`motion-press flex flex-1 flex-col items-center gap-1 py-1.5 text-[0.75rem] font-bold ${
        active ? "text-[var(--color-ns-purple-light)]" : "text-[var(--color-ns-muted)] hover:text-[var(--color-ns-text)]"
      }`}
    >
      {item.icon}
      {item.label}
    </Link>
  );
}

const BOTTOM_LEFT: NavItem[] = [
  { to: "/studio", label: "Home", icon: icon(ICONS.home, 21) },
  { to: "/analysis", label: "Analysis", icon: icon(ICONS.analysis, 21) },
];
const BOTTOM_RIGHT: NavItem[] = [{ to: "/practice", label: "Practice", icon: icon(ICONS.practice, 21) }];

const PROFILE_LINKS: { to: string; label: string }[] = [
  { to: "/settings", label: "Settings" },
  { to: "/dashboard", label: "Progress" },
  { to: "/library", label: "Library" },
];

/** Profile photo when there is one, otherwise initials. */
function AvatarContent({ name, avatar }: { name: string; avatar: string | null }) {
  return avatar ? <img src={avatar} alt="" className="h-full w-full object-cover" /> : <>{initialsOf(name)}</>;
}

function HeaderActions({ name, subtitle, avatar, pathname }: { name: string; subtitle: string; avatar: string | null; pathname: string }) {
  const [open, setOpen] = useState<"notifications" | "profile" | null>(null);
  const { user, logout } = useAuth();
  const { theme: resolvedTheme, setTheme } = useThemeSwitch();
  const navigate = useNavigate();
  const notifRef = useRef<HTMLDivElement>(null);
  const profileRef = useRef<HTMLDivElement>(null);
  const close = useCallback(() => setOpen(null), []);

  useDismiss(notifRef, open === "notifications", close);
  useDismiss(profileRef, open === "profile", close);

  useEffect(() => {
    setOpen(null);
  }, [pathname]);

  function toggleTheme(e: MouseEvent<HTMLButtonElement>) {
    setTheme(resolvedTheme === "light" ? "dark" : "light", e.currentTarget);
  }

  return (
    <>
      <button
        type="button"
        onClick={toggleTheme}
        aria-label={resolvedTheme === "light" ? "Switch to dark theme" : "Switch to light theme"}
        title={resolvedTheme === "light" ? "Switch to dark theme" : "Switch to light theme"}
        className="motion-press flex h-10 w-10 items-center justify-center rounded-xl border border-[var(--color-ns-border)] bg-[var(--color-ns-bg-2)] text-[var(--color-ns-muted)] transition-colors hover:border-[var(--color-ns-border-strong)] hover:text-[var(--color-ns-text)]"
      >
        {resolvedTheme === "light" ? (
          <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
            <path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79Z" />
          </svg>
        ) : (
          <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
            <circle cx="12" cy="12" r="4" />
            <path d="M12 2v2m0 16v2M4.93 4.93l1.41 1.41m11.32 11.32 1.41 1.41M2 12h2m16 0h2M4.93 19.07l1.41-1.41m11.32-11.32 1.41-1.41" />
          </svg>
        )}
      </button>

      <div ref={notifRef} className="relative">
        <button
          type="button"
          aria-label="Notifications"
          aria-expanded={open === "notifications"}
          aria-controls="header-notifications"
          onClick={() => setOpen((v) => (v === "notifications" ? null : "notifications"))}
          className="relative flex h-10 w-10 items-center justify-center rounded-xl border border-[var(--color-ns-border)] bg-[var(--color-ns-bg-2)] text-[var(--color-ns-muted)] transition-colors hover:border-[var(--color-ns-border-strong)] hover:text-[var(--color-ns-text)]"
        >
          {icon(ICONS.bell, 18)}
          {/* No unread dot: there are no notifications yet, and a dot that never clears teaches people to ignore it. */}
        </button>
        {open === "notifications" && (
          <div id="header-notifications" className="ns-popover w-[min(300px,calc(100vw-32px))]" role="region" aria-label="Notifications">
            <div className="px-3 pb-2 pt-2">
              <p className="text-sm font-bold text-[var(--color-ns-text)]">Notifications</p>
            </div>
            <div className="flex items-center gap-3 rounded-[10px] bg-[var(--color-ns-bg-2)] px-3 py-3">
              <span className="ns-icon-tile ns-accent-mint h-8 w-8 rounded-lg">
                <svg width="15" height="15" viewBox="0 0 24 24" fill="none" aria-hidden="true">
                  <path d="M20 6 9 17l-5-5" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" />
                </svg>
              </span>
              <span className="min-w-0">
                <span className="block text-[0.8125rem] font-semibold text-[var(--color-ns-text)]">You're all caught up</span>
                <span className="block text-xs text-[var(--color-ns-muted)]">No new notifications.</span>
              </span>
            </div>
          </div>
        )}
      </div>

      <div ref={profileRef} className="relative">
        <button
          type="button"
          aria-label={`Account menu for ${name || "your profile"}`}
          aria-expanded={open === "profile"}
          aria-controls="header-profile-menu"
          onClick={() => setOpen((v) => (v === "profile" ? null : "profile"))}
          className="flex h-10 items-center gap-2 rounded-xl border border-[var(--color-ns-border)] bg-[var(--color-ns-bg-2)] py-1 pl-1 pr-1.5 transition-colors hover:border-[var(--color-ns-border-strong)] sm:pr-2.5"
        >
          <span className="flex h-8 w-8 flex-shrink-0 items-center justify-center overflow-hidden rounded-[9px] bg-[var(--color-ns-raised)] text-[0.6875rem] font-bold text-[var(--color-ns-text)] ring-1 ring-[var(--color-ns-border-strong)]">
            <AvatarContent name={name} avatar={avatar} />
          </span>
          <span className="hidden text-[0.8125rem] font-semibold text-[var(--color-ns-text)] sm:inline">{firstNameOf(name)}</span>
          <span className={`text-[var(--color-ns-muted)] transition-transform ${open === "profile" ? "rotate-180" : ""}`}>
            {icon(ICONS.chevronDown, 15)}
          </span>
        </button>
        {open === "profile" && (
          <nav id="header-profile-menu" aria-label="Account" className="ns-popover">
            <div className="mb-1 border-b border-[var(--color-ns-border)] px-3 pb-3 pt-2">
              <p className="truncate text-sm font-bold text-[var(--color-ns-text)]">{name || "Musician"}</p>
              {user && <p className="truncate text-xs text-[var(--color-ns-muted)]">{user.email}</p>}
              {subtitle && <p className="truncate text-xs text-[var(--color-ns-muted)]">{subtitle}</p>}
            </div>
            {PROFILE_LINKS.map((link) => (
              <Link
                key={link.to}
                to={link.to}
                className="flex min-h-[40px] items-center rounded-[10px] px-3 text-[0.8125rem] font-semibold text-[var(--color-ns-muted)] transition-colors hover:bg-white/[0.05] hover:text-[var(--color-ns-text)]"
              >
                {link.label}
              </Link>
            ))}
            <button
              type="button"
              onClick={async () => {
                close();
                await logout();
                navigate("/login", { replace: true });
              }}
              className="flex min-h-[40px] w-full items-center rounded-[10px] px-3 text-left text-[0.8125rem] font-semibold text-[var(--color-ns-muted)] transition-colors hover:bg-white/[0.05] hover:text-[var(--color-ns-text)]"
            >
              Sign out
            </button>
          </nav>
        )}
      </div>
    </>
  );
}

export function AppShell({ children }: { children: ReactNode }) {
  const location = useLocation();
  const navigate = useNavigate();
  const [query, setQuery] = useState("");
  const searchInputRef = useRef<HTMLInputElement>(null);

  // Ctrl+K / Cmd+K focuses the header search, as the hint promises.
  useEffect(() => {
    function onKey(e: KeyboardEvent) {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        searchInputRef.current?.focus();
        searchInputRef.current?.select();
      }
    }
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);
  const [mobileNavOpen, setMobileNavOpen] = useState(false);
  const [libraryCount, setLibraryCount] = useState(0);
  const [settingsSheetOpen, setSettingsSheetOpen] = useState(false);
  const [syncDismissed, setSyncDismissed] = useState(() => {
    try {
      return localStorage.getItem("wilsify_dismiss_sync_warn") === "1";
    } catch {
      return false;
    }
  });
  const syncError = useSyncExternalStore(subscribeSyncError, getLastSyncError, () => null);
  const { settings } = useSettings();
  const profile = settings.profile;
  const subtitle = profileSubtitle(profile);

  // Settings screens draw their own header with a back button.
  const meta = location.pathname.startsWith("/settings")
    ? { title: "", subtitle: "" }
    : (SECTION_META[location.pathname] ?? { title: "Wilsify AI", subtitle: "" });
  const isChat = location.pathname === "/assistant";
  const isHome = location.pathname === "/studio" || location.pathname === "/";

  useEffect(() => {
    setMobileNavOpen(false);
    setLibraryCount(getLibrary().length);
  }, [location.pathname]);

  // The greeting follows the clock: a page left open from the morning must not still say "Good morning" in the afternoon.
  const [, setMinute] = useState(0);
  useEffect(() => {
    const id = window.setInterval(() => setMinute((m) => m + 1), 60_000);
    return () => window.clearInterval(id);
  }, []);

  // Saves and deletes anywhere (also in another tab) update the sidebar count straight away.
  useEffect(() => {
    const refresh = () => setLibraryCount(getLibrary().length);
    window.addEventListener(LIBRARY_CHANGED_EVENT, refresh);
    window.addEventListener("storage", refresh);
    return () => {
      window.removeEventListener(LIBRARY_CHANGED_EVENT, refresh);
      window.removeEventListener("storage", refresh);
    };
  }, []);

  useEffect(() => {
    if (!mobileNavOpen) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setMobileNavOpen(false);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [mobileNavOpen]);

  function handleSearch(e: React.FormEvent) {
    e.preventDefault();
    const trimmed = query.trim();
    if (!trimmed) return;
    // Chord symbols (Am7, F#9, Bbmaj7, C/G) go to the chord library; everything else searches saved songs.
    const target = CHORD_SYMBOL.test(trimmed) ? "/chords" : "/library";
    navigate(`${target}?q=${encodeURIComponent(trimmed)}`);
    searchInputRef.current?.blur();
  }

  return (
    <div className="ns-scope flex min-h-screen bg-[var(--color-ns-bg)] text-[var(--color-ns-text)]">
      {/* Desktop sidebar — visible at md (768px) and up */}
      <aside className="sticky top-0 hidden h-screen w-[240px] flex-shrink-0 flex-col bg-[var(--color-ns-bg-2)] px-4 pb-3 pt-5 md:flex">
        <Link to="/studio" className="mb-5 flex flex-shrink-0 items-center px-1">
          <Logo size={37} />
        </Link>
        <div className="flex min-h-0 flex-1 flex-col">
          <SidebarContent
            pathname={location.pathname}
            libraryCount={libraryCount}
            name={profile.displayName}
            subtitle={subtitle}
            avatar={profile.avatar}
          />
        </div>
      </aside>

      {/* Mobile drawer */}
      {mobileNavOpen && (
        <div className="fixed inset-0 z-50 md:hidden" role="dialog" aria-modal="true" aria-label="Navigation">
          <div className="animate-fadeIn absolute inset-0 bg-black/75 backdrop-blur-sm" onClick={() => setMobileNavOpen(false)} />
          <aside className="motion-drawer relative flex h-full w-[280px] flex-col border-r border-[var(--color-ns-border)] bg-[var(--color-ns-bg-2)] px-4 py-5 shadow-2xl">
            <div className="mb-6 flex items-center justify-between px-1">
              <Link to="/studio" onClick={() => setMobileNavOpen(false)}>
                <Logo size={37} />
              </Link>
              <button
                type="button"
                aria-label="Close menu"
                onClick={() => setMobileNavOpen(false)}
                className="flex h-9 w-9 items-center justify-center rounded-lg text-[var(--color-ns-muted)] hover:bg-white/[0.05] hover:text-[var(--color-ns-text)]"
              >
                <svg width="18" height="18" viewBox="0 0 20 20" fill="none" aria-hidden="true">
                  <path d="M5 5l10 10M15 5L5 15" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" />
                </svg>
              </button>
            </div>
            <div className="flex min-h-0 flex-1 flex-col">
              <SidebarContent
                pathname={location.pathname}
                libraryCount={libraryCount}
                name={profile.displayName}
                subtitle={subtitle}
                avatar={profile.avatar}
                onNavigate={() => setMobileNavOpen(false)}
              />
            </div>
          </aside>
        </div>
      )}

      {/* Main content area */}
      <div
        className={`flex min-w-0 flex-1 flex-col ${
          isChat ? "h-[100dvh] overflow-hidden pb-16 md:pb-0" : "min-h-screen pb-24 md:pb-10"
        }`}
      >
        <header className="sticky top-0 z-30 flex h-14 sm:h-16 items-center justify-between gap-3 border-b border-[var(--color-ns-border)] bg-[var(--color-ns-bg)]/90 px-4 backdrop-blur-xl sm:px-6 md:px-8">
          <div className="flex min-w-0 items-center gap-3">
            <button
              type="button"
              aria-label="Open menu"
              onClick={() => setMobileNavOpen(true)}
              className="flex h-9 w-9 flex-shrink-0 items-center justify-center rounded-lg border border-[var(--color-ns-border)] bg-[var(--color-ns-card)] text-[var(--color-ns-text)] transition-colors hover:border-[var(--color-ns-border-strong)] md:hidden"
            >
              <svg width="18" height="18" viewBox="0 0 20 20" fill="none" aria-hidden="true">
                <path d="M3 5h14M3 10h14M3 15h14" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" />
              </svg>
            </button>
            {isHome ? (
              <div className="min-w-0">
                <h1 className="truncate font-heading text-base font-bold text-[var(--color-ns-text)] sm:text-lg">
                  {greeting()}, {firstNameOf(profile.displayName)}
                </h1>
                <p className="hidden truncate text-xs text-[var(--color-ns-muted)] sm:block">
                  Ready to analyze your next track?
                </p>
              </div>
            ) : meta.title ? (
              <div className="min-w-0">
                <h1 className="truncate font-heading text-base font-bold text-[var(--color-ns-text)] sm:text-lg">{meta.title}</h1>
                {meta.subtitle && (
                  <p className="hidden truncate text-xs text-[var(--color-ns-muted)] sm:block">{meta.subtitle}</p>
                )}
              </div>
            ) : (
              <Link to="/studio" className="flex items-center gap-2 md:hidden">
                <Logo size={26} />
              </Link>
            )}
          </div>

          <div className="flex flex-shrink-0 items-center gap-2 sm:gap-2.5">
            <form onSubmit={handleSearch} role="search" className="hidden lg:block">
              <label className="flex cursor-text items-center gap-2 rounded-lg border border-[var(--color-ns-border)] bg-[var(--color-ns-card)] px-3 py-1.5 transition-colors focus-within:border-[var(--color-ns-purple)]/70 focus-within:bg-[var(--color-ns-raised)]">
                <span className="text-[var(--color-ns-dim)]">{icon(ICONS.search, 14)}</span>
                <input
                  ref={searchInputRef}
                  type="search"
                  value={query}
                  onChange={(e) => setQuery(e.target.value)}
                  onKeyDown={(e) => e.key === "Escape" && e.currentTarget.blur()}
                  aria-label="Search songs, chords, or questions"
                  placeholder="Search songs or chords…"
                  className="w-48 bg-transparent text-[0.8125rem] text-[var(--color-ns-text)] placeholder:text-[var(--color-ns-dim)] focus:outline-none focus-visible:rounded-none focus-visible:shadow-none [&::-webkit-search-cancel-button]:hidden xl:w-60"
                />
                <kbd className="rounded border border-[var(--color-ns-border)] bg-[var(--color-ns-bg-2)] px-1.5 py-0.5 text-[0.625rem] font-mono text-[var(--color-ns-dim)]">
                  Ctrl K
                </kbd>
              </label>
            </form>

            <HeaderActions name={profile.displayName} subtitle={subtitle} avatar={profile.avatar} pathname={location.pathname} />
          </div>
        </header>

        {syncError && !syncDismissed && (
          <div className="px-3 py-1.5 sm:px-6 md:px-8">
            <div
              role="status"
              className="flex items-center justify-between gap-2 rounded-xl border border-[var(--color-ns-amber)]/40 bg-[var(--color-ns-amber)]/10 px-3 py-1.5 text-xs text-[var(--color-ns-amber)]"
            >
              <div className="flex min-w-0 items-center gap-2">
                <span className="flex h-1.5 w-1.5 shrink-0 rounded-full bg-[var(--color-ns-amber)]" />
                <h2 className="shrink-0 text-xs font-semibold">Cloud Sync Unavailable</h2>
                <span className="truncate text-[11px] text-[var(--color-ns-muted)] sm:text-xs">
                  — {syncError}
                </span>
              </div>
              <button
                type="button"
                aria-label="Dismiss"
                onClick={() => {
                  setSyncDismissed(true);
                  try {
                    localStorage.setItem("wilsify_dismiss_sync_warn", "1");
                  } catch {}
                  clearSyncError();
                }}
                className="shrink-0 rounded-lg p-1 text-[var(--color-ns-muted)] hover:bg-white/[0.08] hover:text-[var(--color-ns-text)]"
              >
                <span className="sr-only">Dismiss</span>
                <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                  <path d="M18 6L6 18M6 6l12 12" />
                </svg>
              </button>
            </div>
          </div>
        )}

        <main className={`min-w-0 flex-1 ${isChat ? "min-h-0 flex flex-col" : ""}`}>
          <PageTransition routeKey={location.pathname}>{children}</PageTransition>
        </main>
      </div>

      {/* Mobile bottom navigation with raised center upload action */}
      <nav aria-label="Primary" className="bottom-nav-blur fixed inset-x-0 bottom-0 z-40 border-t border-[var(--color-ns-border)] bg-[var(--color-ns-bg-2)]/95 backdrop-blur-xl pb-[max(env(safe-area-inset-bottom),6px)] md:hidden">
        <div className="flex h-14 items-center px-2">
          {BOTTOM_LEFT.map((item) => (
            <BottomLink key={item.to} item={item} pathname={location.pathname} />
          ))}
          <div className="flex flex-1 justify-center">
            <Link
              to="/upload"
              aria-label="Analyze a song"
              className="-mt-3 flex h-11 w-11 items-center justify-center rounded-xl border border-white/15 bg-[var(--color-ns-purple)] text-white shadow-md transition-transform active:scale-95"
            >
              {icon(ICONS.plus, 18)}
            </Link>
          </div>
          {BOTTOM_RIGHT.map((item) => (
            <BottomLink key={item.to} item={item} pathname={location.pathname} />
          ))}
          <button
            type="button"
            onClick={() => setSettingsSheetOpen(true)}
            aria-label="Settings and Profile"
            className="flex flex-1 flex-col items-center gap-1 py-1 text-[0.6875rem] font-semibold text-[var(--color-ns-muted)] transition-colors hover:text-[var(--color-ns-text)]"
          >
            {icon(ICONS.settings, 19)}
            Settings
          </button>
        </div>
      </nav>

      {/* Dedicated Settings & Profile Bottom Sheet */}
      <SettingsSheet open={settingsSheetOpen} onClose={() => setSettingsSheetOpen(false)} />
    </div>
  );
}
