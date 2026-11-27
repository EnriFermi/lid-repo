# Choosing sigma for LID: nature of the knees and a gain diagnostic

Internal technical note, dated 3 September 2026 (English translation of the Russian original).

- `sigma_selection_and_knees.tex` -- the note (sections: exact Gaussian identities, Gaussian-tube model, one-forward gain probe, proposed plateau-window selector, measured results, confirmatory experiment).
- `figures/torus_curves.png` -- corrected VE run on the two-scale torus (labels already English).
- `figures/tube_thickness_prediction.png` -- Gaussian-tube thickness prediction (labels already English).

Status labels are kept as in the source: Measured / Interpretation / Proposal / Not established.
Main claims: the max-slope point of the tube is the centre of the D-to-d transition (exact, tube model);
the gain probe estimates it well (measured); using it directly as the LID scale fails (measured negative result);
the plateau-window selector is a proposal; a real known-LID test is not yet done.
Code paths in the reproducibility map refer to the nested research repository and are not included here.
Build: `pdflatex sigma_selection_and_knees.tex` (two runs for the table of contents).
