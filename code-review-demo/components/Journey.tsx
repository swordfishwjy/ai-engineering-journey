const WEEKS = [
	{
		week: "Week 1",
		title: "LLM APIs as unreliable network calls",
		built: [
			"Async FastAPI + SSE streaming with jittered retries",
			"Concurrent structured extraction (Pydantic schemas, bounded with a semaphore)",
			"Prompt-injection defense: untrusted text is delimited data",
			"Sliding-window + summary memory; a native tool-calling loop with a step cap",
		],
		carried:
			"Structured output for every review and fix; all PR text is treated as untrusted data; fakes injected so tests cost $0.",
	},
	{
		week: "Week 2",
		title: "RAG, measured",
		built: [
			"Chunking → pgvector HNSW + Postgres full-text search",
			"Hybrid search (RRF) + cross-encoder rerank: R@5 0.51 → 0.77 on a 40-question golden set (8,118 chunks)",
			"Answers with citations that are checked against the retrieved sources",
			"Corrective RAG: grade → rewrite once → refuse",
		],
		carried:
			'Evaluate on a golden set before claiming anything. "Cite or drop": a finding outside its function is discarded. (The RAG system itself is a separate project.)',
	},
	{
		week: "Week 3",
		title: "Agents as state machines",
		built: [
			"ReAct loop from scratch on native tool calling",
			"LangGraph router: checkpoints, replay and fork (time travel)",
			"Human-in-the-loop with interrupt() / Command(resume)",
			"Supervisor multi-agent with a hop budget; Code Review Agent design",
		],
		carried:
			"The graph itself: Send fan-out, reducers for parallel writes, interrupt() for approval, loop budgets.",
	},
	{
		week: "Week 4",
		title: "Tools, sandboxing, shipping",
		built: [
			"MCP server exposing the same diff/AST analysis to Claude Code and a ReAct agent (separate from the review graph)",
			"Docker sandbox: no network, read-only, capped; a test-driven fix loop",
			"Live UI: FastAPI + SSE streaming LangGraph task events",
			"Postgres checkpoints (runs survive restarts); a reverse-the-fix eval on real PRs",
		],
		carried:
			"Everything on this page: the real agent, its sandbox, its UI, and the eval you can replay above.",
	},
];

export function Journey() {
	return (
		<div className="grid gap-4 md:grid-cols-2">
			{WEEKS.map((w) => (
				<article
					key={w.week}
					className="rounded-lg border border-slate-200 bg-white p-5 shadow-sm"
				>
					<p className="text-xs font-semibold tracking-wide text-blue-700 uppercase">
						{w.week}
					</p>
					<h3 className="mb-2 text-base font-semibold text-slate-900">
						{w.title}
					</h3>
					<ul className="mb-3 list-disc space-y-1 pl-5 text-sm text-slate-700">
						{w.built.map((b) => (
							<li key={b}>{b}</li>
						))}
					</ul>
					<p className="border-t border-slate-100 pt-2 text-sm text-slate-600">
						<span className="font-semibold text-slate-800">
							Ideas carried into the agent:{" "}
						</span>
						{w.carried}
					</p>
				</article>
			))}
		</div>
	);
}
