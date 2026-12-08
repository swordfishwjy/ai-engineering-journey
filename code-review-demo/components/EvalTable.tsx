import { cost, type Row } from "@/lib/trace";

const ok = (v: boolean | string) =>
	v === true || v === "✔" ? (
		<span className="text-green-700">✔</span>
	) : (
		<span className="text-red-700">✘</span>
	);

export function EvalTable({ rows, repo }: { rows: Row[]; repo: string }) {
	const total = rows.reduce(
		(a, r) => ({
			input_tokens: a.input_tokens + r.usage.input_tokens,
			output_tokens: a.output_tokens + r.usage.output_tokens,
		}),
		{ input_tokens: 0, output_tokens: 0 },
	);
	const fixed = rows.filter((r) => r["hidden T"] === "✔").length;
	return (
		<div className="overflow-x-auto rounded-lg border border-slate-200 bg-white shadow-sm">
			<table className="w-full text-left text-sm">
				<thead className="bg-slate-50 text-xs text-slate-600">
					<tr>
						{[
							"PR",
							"Bug flagged",
							"Blocking",
							"Fix proposals",
							"Agent's tests",
							"Hidden test T",
							"Full suite",
							"Outcome",
							"Tokens in / out",
						].map((h) => (
							<th key={h} className="px-3 py-2 font-semibold">
								{h}
							</th>
						))}
					</tr>
				</thead>
				<tbody className="divide-y divide-slate-100">
					{rows.map((r) => (
						<tr key={r.case}>
							<td className="px-3 py-2">
								<a
									href={`https://github.com/${repo}/pull/${r.pr}`}
									target="_blank"
									rel="noreferrer"
									className="underline"
								>
									#{r.pr}
								</a>
							</td>
							<td className="px-3 py-2">{ok(r.flagged)}</td>
							<td className="px-3 py-2">{r.blocking}</td>
							<td className="px-3 py-2">{r.proposals}</td>
							<td className="px-3 py-2">{r["agent tests"]}</td>
							<td className="px-3 py-2">{ok(r["hidden T"])}</td>
							<td className="px-3 py-2">{ok(r["full suite"])}</td>
							<td className="px-3 py-2 text-slate-700">{r.outcome}</td>
							<td className="px-3 py-2 font-mono text-xs">
								{r.usage.input_tokens.toLocaleString("en-US")} /{" "}
								{r.usage.output_tokens.toLocaleString("en-US")}
							</td>
						</tr>
					))}
				</tbody>
				<tfoot className="bg-slate-50 text-xs text-slate-700">
					<tr>
						<td colSpan={9} className="px-3 py-2">
							<b>
								{fixed}/{rows.length}
							</b>{" "}
							bugs fixed and verified by the hidden test ·{" "}
							{rows.reduce((a, r) => a + r.calls, 0)} Claude calls ·{" "}
							{total.input_tokens.toLocaleString("en-US")} in /{" "}
							{total.output_tokens.toLocaleString("en-US")} out tokens · ≈ $
							{cost(total).toFixed(4)} for the whole eval
						</td>
					</tr>
				</tfoot>
			</table>
		</div>
	);
}
