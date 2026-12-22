import { Check, Circle, CircleDashed, X } from "lucide-react";
import { TARGETS, TEAM, type Verdict } from "@/lib/content";

const LOOK: Record<Verdict, { icon: typeof Check; tone: string }> = {
  Met: { icon: Check, tone: "text-good" },
  "Met on synthetic scenes": { icon: Check, tone: "text-good" },
  Partly: { icon: Circle, tone: "text-warn" },
  Pending: { icon: CircleDashed, tone: "text-ink-2" },
  "Not met": { icon: X, tone: "text-bad" },
};

export function StatusTable() {
  return (
    <table className="w-full border-collapse text-left text-ui">
      <thead className="max-md:sr-only">
        <tr className="border-b border-line text-ink-2">
          <th scope="col" className="py-3 pr-6 font-medium">Target in the plan</th>
          <th scope="col" className="py-3 pr-6 font-medium">What we measured</th>
          <th scope="col" className="py-3 font-medium">Verdict</th>
        </tr>
      </thead>
      <tbody>
        {TARGETS.map((t) => {
          const { icon: Icon, tone } = LOOK[t.verdict];
          return (
            <tr key={t.target} className="border-b border-line align-top max-md:grid max-md:gap-1 max-md:py-4 md:[&>*]:py-3.5">
              <th scope="row" className="pr-6 font-semibold md:w-[40%]">{t.target}</th>
              <td className="pr-6 text-ink-2">{t.result}</td>
              <td className={`font-medium md:w-[15rem] ${tone}`}>
                <span className="inline-flex items-start gap-2"><Icon className="mt-0.5 size-4 shrink-0" strokeWidth={2.25} aria-hidden />{t.verdict}</span>
              </td>
            </tr>
          );
        })}
      </tbody>
    </table>
  );
}

export function Status() {
  return (
    <section className="wrap py-24 md:py-32" aria-labelledby="status">
      <h2 id="status" className="max-w-[18ch] text-headline font-bold">What holds, and what doesn’t yet</h2>
      <p className="mt-4 mb-10 max-w-[60ch] text-ink-2">
        Eleven targets from the project plan. Every module is built and tested. The trained DriveSPLIT model and the closed-loop drive are still ahead.
      </p>
      <StatusTable />
    </section>
  );
}

export function Team() {
  return (
    <ul>
      {TEAM.map((m) => (
        <li key={m.id} className="group grid gap-x-8 border-t border-line py-5 md:grid-cols-[1.1fr_1.3fr_10rem] md:items-baseline">
          <span className="flex items-baseline gap-3 text-title font-semibold">
            <span className="size-3 self-center rounded-patch bg-fill-2 transition-colors duration-150 group-hover:bg-accent" aria-hidden />
            {m.name}
          </span>
          <span className="text-ink-2 max-md:pl-6">{m.role}</span>
          <span className="text-ui text-ink-2 max-md:pl-6">{m.path}</span>
        </li>
      ))}
    </ul>
  );
}
