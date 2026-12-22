"use client";

import { usePathname } from "next/navigation";
import { DATA_LICENCE, REPO, REPORT } from "@/lib/content";

export function SiteFooter() {
  // Same edges as the page above it.
  const wrap = /^\/(explore|frame|compare|lab|results)/.test(usePathname()) ? "wrap-app" : "wrap";
  return (
    <footer data-chrome className="mt-auto border-t border-line">
      <div className={`${wrap} flex flex-col gap-4 py-8 text-ui text-ink-2 md:flex-row md:items-start md:justify-between md:gap-12`}>
        <p className="max-w-[62ch]">
          CSE 429 Computer Vision, E-JUST, Fall 2026. Instructor: Dr. Ahmed Gomaa. This work was made using the SimLingo dataset, provided by
          Wayve Technologies Ltd (<a className="link" href={DATA_LICENCE}>licence</a>).
        </p>
        <ul className="flex shrink-0 gap-6">
          <li><a className="link inline-block py-2 -my-2" href={REPORT}>Report</a></li>
          <li><a className="link inline-block py-2 -my-2" href={REPO}>Code</a></li>
        </ul>
      </div>
    </footer>
  );
}
