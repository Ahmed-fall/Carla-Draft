import Link from "next/link";
import { HeroDrive } from "@/components/hero-drive";
import { Audit } from "@/components/story/audit";
import { HowItWorks } from "@/components/story/how-it-works";
import { OneDecision } from "@/components/story/one-decision";
import { Status, Team } from "@/components/story/status";
import { TwoCuts } from "@/components/story/two-cuts";
import { REPORT } from "@/lib/content";

export default function Home() {
  return (
    <>
      <HeroDrive />
      <OneDecision />
      <HowItWorks />
      <TwoCuts />
      <Audit />
      <Status />
      <section className="wrap pb-24 md:pb-32" aria-labelledby="team">
        <h2 id="team" className="mb-10 text-headline font-bold">Six people, one module each</h2>
        <Team />
      </section>
      <section className="bg-accent text-on-accent" aria-labelledby="open">
        <div className="wrap flex flex-col gap-8 py-16 md:flex-row md:items-end md:justify-between md:py-20">
          <h2 id="open" className="max-w-[16ch] text-headline font-bold">Pick a frame. Take its tokens away. See what it does.</h2>
          <div className="flex flex-wrap gap-3">
            <Link href="/explore" className="btn bg-on-accent text-[#fff4ec]">Open the demo</Link>
            <a href={REPORT} className="btn bg-on-accent/10">Read the report</a>
          </div>
        </div>
      </section>
    </>
  );
}
