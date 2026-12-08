import type { Finding } from "@/lib/trace";

const BADGE: Record<Finding["severity"], string> = {
	blocking: "bg-red-100 text-red-800 ring-red-200",
	warning: "bg-amber-100 text-amber-800 ring-amber-200",
	info: "bg-slate-100 text-slate-700 ring-slate-200",
};

export function FindingsPanel({
	findings,
	dropped,
}: {
	findings: Finding[];
	dropped: number;
}) {
	if (!findings.length)
		return <p className="text-sm text-slate-600">No findings.</p>;
	return (
		<ul className="space-y-3">
			{findings.map((f) => (
				<li
					key={`${f.file}:${f.line}:${f.tool}`}
					className="rounded-md border border-slate-200 p-3"
				>
					<div className="mb-1 flex flex-wrap items-center gap-2 text-xs">
						<span
							className={`rounded px-1.5 py-0.5 font-semibold ring-1 ${BADGE[f.severity]}`}
						>
							{f.severity}
						</span>
						<code className="font-mono text-slate-700">
							{f.file}:{f.line}
						</code>
						<span className="text-slate-500">
							via {f.tool === "llm" ? "Claude" : f.tool}
						</span>
					</div>
					<p className="text-sm leading-6 text-slate-800">{f.message}</p>
				</li>
			))}
			{dropped > 0 && (
				<li className="text-xs text-slate-500">
					{dropped} LLM finding(s) dropped: their line was outside the reviewed
					function.
				</li>
			)}
		</ul>
	);
}
