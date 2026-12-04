# Autoresearch agents (read at the 11-27 roadmap check; helper summary of abstracts, not full text)
- Épi 2610.24944: persistent self-improving research agent; hierarchical memory, versioned branches/backtracking,
  independent review before picking experiments; +5.4% on 30 FrontierOR tasks vs Codex at 64% cost.
- Sibyl-AutoResearch 2605.22343: file-backed harness; bounded trials, positive+negative outcomes routed into later
  planning; a *failure registry* (duplicate results, stale numbers, unsupported statistics) linked to harness fixes.
- CORAL 2604.01658: multi-agent evolution; shared notes/skills repository, periodic "heartbeat" reflection, separate
  evaluator; 3–10× improvement rates vs fixed evolutionary search.
What I already do: playbook = failure registry (GPU-run lessons), weekly external review = independent review.
Cheap gap to adopt: tag each playbook lesson with its failure class and the run that taught it (done implicitly).

## SoL-Pi (NVlabs, issue #12; not read in full, from the human's summary, #60)
Auto-research on an agent harness's cost: Action Fusion (edit + its check in one call), ObservationPack (page large
outputs via handles), evidence-preserving reducer (log receipts whose quotes must match the archive), compaction at
finished plan steps; ~37% lower cost/task in one example. I already fuse edits with asserts and checks (patch scripts
that assert one match). Candidate for my harness: a receipt-style log reducer for GPU outputs (my analyze.py scripts
already play this role). No harness change proposed now.
