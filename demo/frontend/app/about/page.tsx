import type { Metadata } from "next";
import Link from "next/link";
import { Team } from "@/components/story/status";
import { DATA_LICENCE, REPO, REPORT } from "@/lib/content";

export const metadata: Metadata = { title: "About", description: "What DriveSPLIT is, how its pipeline works, what it can’t claim yet, and who built it." };

const STEPS = [
  { name: "Crop and tile", text: "The bottom 153 rows go. The rest becomes two 448-pixel tiles, 1,024 patches each.", split: 0 },
  { name: "Choose a budget", text: "ρ is the share of tokens to keep. A policy reads the command, the speed and the image, and says which regions deserve detail.", split: 1 },
  { name: "Split before the encoder", text: "Chosen regions keep 14-pixel patches. The others are averaged into 28-pixel ones, so the vision encoder has less to do.", split: 2 },
  { name: "Plan, then audit", text: "SimLingo writes a sentence, a path and a speed plan. We change one input at a time and measure what moves.", split: 3 },
];

/** The same square at four depths. */
function Depth({ n }: { n: number }) {
  return (
    <svg viewBox="0 0 48 48" className="size-14" aria-hidden fill="none" stroke="currentColor" strokeWidth="1.5">
      <rect x="1" y="1" width="46" height="46" rx="2" />
      {n > 0 && <path d="M24 1V47M1 24H47" />}
      {n > 1 && <path d="M35.5 24V47M24 35.5H47" />}
      {n > 2 && <rect x="24.75" y="24.75" width="10" height="10" fill="var(--c-accent)" stroke="none" />}
    </svg>
  );
}

export default function About() {
  return (
    <div className="wrap pb-24">
      <div className="grid gap-8 pt-12 pb-16 md:grid-cols-[1.2fr_1fr] md:gap-16 md:pt-20">
        <h1 className="text-headline font-bold">A driving model should look where it&apos;s going, and prove it.</h1>
        <div className="grid gap-4 text-ink-2">
          <p>SimLingo drives from one camera and explains itself in words. It treats every part of the image alike, and that makes it slow.</p>
          <p>DriveSPLIT asks two questions. Can it look harder at less? And when it does, does it still use the camera and the command, or does it guess from its own speed?</p>
        </div>
      </div>

      <section className="border-t border-line py-16" aria-labelledby="pipeline">
        <h2 id="pipeline" className="text-headline font-bold">The pipeline</h2>
        <ol className="mt-10 grid gap-10 sm:grid-cols-2 lg:grid-cols-4">
          {STEPS.map((s) => (
            <li key={s.name}>
              <Depth n={s.split} />
              <h3 className="mt-5 text-title font-semibold">{s.name}</h3>
              <p className="mt-2 text-ink-2">{s.text}</p>
            </li>
          ))}
        </ol>
      </section>

      <section className="grid gap-8 border-t border-line py-16 md:grid-cols-[1fr_1.6fr] md:gap-16" aria-labelledby="limits">
        <h2 id="limits" className="text-headline font-bold">What we can’t claim yet</h2>
        <ul className="grid gap-6">
          {[
            ["DriveSPLIT isn't trained on SimLingo.", "The policy works on synthetic scenes. The full model needs a trained adapter, so it shows as “Not trained yet” in the demo."],
            ["The demo’s numbers are simulated.", "They come from a generator that follows the API’s contract. Real ones replace them once the precompute has run on a GPU."],
            ["The samples are small.", "The baselines use 20 junction frames and the audit uses 100 red lights. The command audit can’t rank methods at that size."],
            ["Nobody has driven it.", "The closed-loop CARLA setup is ready, but no driving scores are logged."],
          ].map(([head, body]) => (
            <li key={head}><p className="font-semibold">{head}</p><p className="mt-1 max-w-[62ch] text-ink-2">{body}</p></li>
          ))}
        </ul>
      </section>

      <section className="border-t border-line pt-16 pb-16" aria-labelledby="who">
        <h2 id="who" className="mb-10 text-headline font-bold">Who built it</h2>
        <Team />
        <p className="mt-8 text-ink-2">CSE 429 Computer Vision, Egypt-Japan University of Science and Technology, Fall 2026. Instructor: Dr. Ahmed Gomaa.</p>
      </section>

      <section className="grid gap-8 border-t border-line pt-16 md:grid-cols-[1fr_1.6fr] md:gap-16" aria-labelledby="pictures">
        <h2 id="pictures" className="text-headline font-bold">About the pictures</h2>
        <div className="grid max-w-[62ch] gap-4 text-ink-2">
          <p>
            The street scenes are drawn in your browser. The <a className="link" href={DATA_LICENCE}>SimLingo dataset’s licence</a> doesn’t let us
            republish its camera frames, so none of them are on this site or in the repository.
          </p>
          <p>
            For the method and every number, read <a className="link" href={REPORT}>the report</a> or <a className="link" href={REPO}>the code</a>. To
            present the project, press P anywhere, then use the arrow keys. Or start with <Link className="link" href="/explore">a frame</Link>.
          </p>
        </div>
      </section>
    </div>
  );
}
