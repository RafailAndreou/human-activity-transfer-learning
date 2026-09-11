# Local thesis files

The Greek manuscript is `thesis_el.md`. It and its rendered DOCX/PDF are
intentionally excluded from Git; the build script remains tracked.

Build the Word draft with the bundled document Python runtime or another
environment containing `python-docx`:

```powershell
python .\thesis\build_thesis.py
```

Before submission, replace the draft cover with the university's required
template and provide the institution, department, student identifier,
supervisor, official title, academic year, and submission date. Rebuild after
the experimental tables and conclusions are final. The DOCX and PDF must then
be rendered and inspected page by page; successful file creation alone is not
a layout check.

The manuscript is the content source of truth. Tracked summaries under
`docs/experiments/` contain the portable evidence for numerical claims without
publishing the manuscript or local checkpoints.
