# Dry run, not the permanent record

A complete real-data cycle on 2026-11-30, kept as evidence the machinery works.
It is NOT the start of the forward record, because it ran under whole-share
execution, which made the equal-weight benchmark unimplementable: 186 of 496
target names cost more than $100,000 x their weight, leaving 37.5% of intended
weight unheld and the book biased towards cheap stocks.

Execution was changed to fractional shares before the permanent record opened.
See PAPER_RULES in qm/cycle.py and the note in paper/README.md.
