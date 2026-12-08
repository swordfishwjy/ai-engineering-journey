// Unified diff with +/- coloring. No library: a diff is lines with a one-character prefix.
export function DiffView({
	diff,
	maxHeight = "20rem",
}: {
	diff: string;
	maxHeight?: string;
}) {
	return (
		<pre
			className="overflow-auto rounded-md border border-slate-200 bg-slate-50 py-2 font-mono text-xs leading-5"
			style={{ maxHeight }}
		>
			{diff.split("\n").map((l, i) => {
				const cls =
					l.startsWith("+++") ||
					l.startsWith("---") ||
					l.startsWith("diff ") ||
					l.startsWith("index ")
						? "text-slate-400"
						: l.startsWith("+")
							? "bg-green-50 text-green-800"
							: l.startsWith("-")
								? "bg-red-50 text-red-800"
								: l.startsWith("@@")
									? "text-sky-700"
									: "text-slate-700";
				return (
					<div key={i} className={`px-3 whitespace-pre ${cls}`}>
						{l || " "}
					</div>
				);
			})}
		</pre>
	);
}
