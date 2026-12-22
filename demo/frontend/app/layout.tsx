import type { Metadata, Viewport } from "next";
import { Suspense, type ReactNode } from "react";
import { Presentation } from "@/components/presentation";
import { Providers } from "@/components/providers";
import { SiteFooter } from "@/components/site-footer";
import { SiteHeader } from "@/components/site-header";
import "./globals.css";

export const metadata: Metadata = {
  metadataBase: new URL(process.env.NEXT_PUBLIC_SITE_URL ?? "http://localhost:3000"),
  title: { default: "DriveSPLIT: look hard where it matters", template: "%s | DriveSPLIT" },
  description:
    "DriveSPLIT splits a driving camera frame into fine patches where the car is about to go and coarse ones everywhere else, then audits whether the model still looks at the road and follows its command.",
  openGraph: { type: "website", siteName: "DriveSPLIT" },
};
export const viewport: Viewport = { themeColor: [{ color: "#eff2f5" }] };

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en" suppressHydrationWarning>
      <body className="flex min-h-dvh flex-col font-sans text-body">
        <Providers>
          <a href="#main" className="btn btn-primary fixed top-2 left-2 z-50 -translate-y-20 focus:translate-y-0">Skip to content</a>
          <SiteHeader />
          <main id="main" tabIndex={-1} className="min-h-[calc(100dvh-4rem)] flex-1 outline-none">{children}</main>
          <SiteFooter />
          <Suspense>
            <Presentation />
          </Suspense>
        </Providers>
      </body>
    </html>
  );
}
