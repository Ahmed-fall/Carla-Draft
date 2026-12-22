import Link from "next/link";

export default function NotFound() {
  return (
    <div className="wrap py-24">
      <h1 className="text-headline font-bold">This page was cropped out</h1>
      <p className="mt-3 max-w-[50ch] text-ink-2">There&apos;s nothing at this address. The frames and the results are a click away.</p>
      <div className="mt-8 flex flex-wrap gap-3">
        <Link href="/explore" className="btn btn-primary">Pick a frame</Link>
        <Link href="/results" className="btn btn-quiet">See the results</Link>
      </div>
    </div>
  );
}
