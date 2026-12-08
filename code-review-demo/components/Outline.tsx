"use client";

import { useEffect, useState } from "react";

export const OUTLINE = [
	{ id: "overview", label: "Overview" },
	{ id: "how", label: "How it works" },
	{ id: "demo", label: "Interactive replay" },
	{ id: "eval", label: "Evaluation" },
	{ id: "architecture", label: "What runs where" },
	{ id: "journey", label: "How it was built" },
];

// Left sidebar with scroll-spy: the section crossing the band 30–40% down the viewport is "current".
export function Outline() {
	const [active, setActive] = useState(OUTLINE[0].id);

	useEffect(() => {
		const io = new IntersectionObserver(
			(entries) => {
				const hit = entries.find((e) => e.isIntersecting);
				if (hit) setActive(hit.target.id);
			},
			{ rootMargin: "-30% 0px -60% 0px" },
		);
		for (const { id } of OUTLINE) {
			const el = document.getElementById(id);
			if (el) io.observe(el);
		}
		return () => io.disconnect();
	}, []);

	return (
		<aside className="hidden w-56 shrink-0 border-r border-slate-200 bg-white lg:block">
			<nav
				aria-label="Page outline"
				className="sticky top-0 flex h-screen flex-col px-5 py-8"
			>
				<p className="mb-1 flex items-center gap-2 font-semibold text-slate-900">
					{/* eslint-disable-next-line @next/next/no-img-element -- static SVG, nothing to optimize */}
					<img src="/icon.svg" alt="" className="size-6" />
					Code Review Agent
				</p>
				<p className="mb-6 text-xs text-slate-500">demo · replayed runs</p>
				<ol className="space-y-1 text-sm">
					{OUTLINE.map(({ id, label }, i) => (
						<li key={id}>
							<a
								href={`#${id}`}
								aria-current={active === id ? "location" : undefined}
								className={`flex gap-2 rounded-md border-l-2 px-3 py-1.5 transition ${
									active === id
										? "border-blue-600 bg-blue-50 font-semibold text-blue-800"
										: "border-transparent text-slate-600 hover:bg-slate-50 hover:text-slate-900"
								}`}
							>
								<span className="w-4 text-slate-400 tabular-nums">{i + 1}</span>
								{label}
							</a>
						</li>
					))}
				</ol>
			</nav>
		</aside>
	);
}
