# The standard every recommendation is judged against

Simon's design preferences, given 2026-12-12 for this investigation (his words, lightly reflowed). They are **preferences, not religious rules**: apply judgment.

**Who the code is for.** "I am a data scientist and AI research scientist, not a software engineer, professional developer, or software architect. Software engineering is a means to an end for me: conducting research, developing models, and building useful ML pipelines. ... I am one person. I need to be able to understand, operate, debug, extend, and maintain the software myself."

So the software must be:
- **Simple:** avoid unnecessary complexity, abstractions, layers, frameworks, and architectural machinery.
- **Clean:** readable, logically organized, explicit, easy to understand.
- **Extensible:** new functionality, experiments, models and pipeline stages can be added without redesigning everything.
- **Maintainable:** maintaining the codebase must not become a substantial ongoing job in itself.
- **Practical:** solutions that work well in the real world over theoretically perfect designs.

**Design principles (heuristics, not requirements to add structure).** Low level: SRP, OCP, LSP, ISP, DIP. High level: REP, CCP, CRP, ADP, SDP, SAP.

**Repository organization: the repository should scream what it does.**
- Files and folders organized around clear responsibilities and concepts.
- The package structure is understandable from the directory tree alone.
- One main class or concept per file.
- No dumping grounds of unrelated helpers, types and constants.
- Tightly coupled things stay together when that makes sense.
- Composition over unnecessary inheritance.
- Functionality can be located without understanding the entire codebase first.
- (Earlier the same day:) "when I open a script, it makes sense to humans ... classes and functions are neatly sorted, that they are not hidden away in source files of thousands of lines, but that things look like a well-ordered tool shed, and when I open the door I can see what's going on."

**Keep things lean.**
- Minimum machinery: the least machinery necessary to solve the actual problem.
- Direct representation: domain concepts and operations represented directly, not through extra architectural layers.
- Explicit state: inputs, outputs, configuration, dependencies, state and side effects are visible.
- WET before DRY: understandable duplication over premature or incorrect abstraction; abstract only when a genuine common concept has emerged.
- Convergence: refactoring must make the codebase meaningfully simpler or better; no endless architectural cleanup.
- Local improvement: small, coherent improvements over rewrites or unrelated refactoring.

**Convergence, stated on its own.** "One thing I particularly want to avoid is a codebase that never feels finished." Every abstraction, layer, class, interface, factory or architectural change needs a concrete justification; none to solve hypothetical future problems or to satisfy a principle for its own sake. "When existing code is clear, correct, tested, and reasonably extensible, **leave it alone**." "Ultimately, I want good engineering without unnecessary engineering."

Also binding: `~/.claude/rules/design-preferences.md` (priority order correctness → clarity → simplicity → testability → maintainability → extensibility → elegance; a fix earns its overhead; prefer a bounded local change over a permanent guard in a shared file).

## What this means for each report in this folder
- A recommendation from the literature that adds machinery is reported with its cost, and rejected unless it removes a demonstrated source of bugs in this codebase.
- Each part has a section "what the sources suggest that we should NOT do, and why".
- Lists of proposed moves are finite and ordered, with a stated stopping point and a list of files that are fine as they are.
