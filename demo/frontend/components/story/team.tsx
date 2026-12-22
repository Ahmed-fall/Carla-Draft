import { TEAM } from "@/lib/content";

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
