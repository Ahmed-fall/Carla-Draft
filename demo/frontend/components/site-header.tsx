"use client";

import { Moon, Sun } from "lucide-react";
import { motion } from "motion/react";
import { useTheme } from "next-themes";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { useDark } from "@/lib/use-dark";
import { Mark } from "./logo";

const NAV = [
  { href: "/explore", label: "Demo", match: /^\/(explore|frame|compare|lab)/ },
  { href: "/results", label: "Results", match: /^\/results/ },
  { href: "/about", label: "About", match: /^\/about/ },
];

export function SiteHeader() {
  const path = usePathname();
  const home = path === "/";
  const wide = NAV.some((n) => n.href !== "/about" && n.match.test(path));
  return (
    <header data-chrome className={home ? "absolute inset-x-0 top-0 z-30" : "sticky top-0 z-30 border-b border-line bg-bg"}>
      <div className={`${wide ? "wrap-app" : "wrap"} flex h-16 items-center gap-2`}>
        <Link href="/" className="mr-auto flex min-h-11 items-center gap-2.5 text-body font-bold tracking-[-0.01em]">
          <Mark className="size-6" />
          <span className="pt-0.5">DriveSPLIT</span>
        </Link>
        <nav aria-label="Main">
          <ul className="flex">
            {NAV.map((n) => {
              const on = n.match.test(path);
              return (
                <li key={n.href}>
                  <Link
                    href={n.href}
                    aria-current={on ? "page" : undefined}
                    className={`relative flex min-h-11 items-center px-2 pt-0.5 text-ui font-medium min-[400px]:px-3 sm:px-3.5 ${on || home ? "text-ink" : "text-ink-2 hover:text-ink"}`}
                  >
                    {n.label}
                    {on && <motion.span layoutId="nav" className="absolute inset-x-2 bottom-1 min-[400px]:inset-x-3 sm:inset-x-3.5 h-0.5 bg-accent" transition={{ type: "spring", duration: 0.4, bounce: 0 }} />}
                  </Link>
                </li>
              );
            })}
          </ul>
        </nav>
        <ThemeToggle />
      </div>
    </header>
  );
}

function ThemeToggle() {
  const { setTheme } = useTheme();
  const dark = useDark();
  const Icon = dark ? Sun : Moon;
  return (
    <button
      type="button"
      onClick={() => setTheme(dark ? "light" : "dark")}
      aria-label={dark ? "Switch to day" : "Switch to night"}
      className="grid size-11 place-items-center rounded-control text-ink max-sm:-mr-3 transition-[scale] duration-150 ease-out active:scale-95"
    >
      <Icon className="size-[1.125rem]" strokeWidth={1.75} aria-hidden />
    </button>
  );
}
