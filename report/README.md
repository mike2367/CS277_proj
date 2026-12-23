# CS277 Final Course Project Report (ACM Proceedings `sigconf` Template)

This directory is a self-contained, Overleaf-ready ACM Proceedings (`acmart` `sigconf`) LaTeX project following https://www.acm.org/publications/proceedings-template and structured after Schumaker & Chen (2009), *The AZFinText System* (ACM TOIS).

## Contents
- `main.tex` — Complete ACM `sigconf` two-column manuscript (`Abstract`, `Introduction`, `Related Work`, `Problem Statement`, `Methods`, `Experiments`, `Conclusion`)
- `references.bib` — Complete BibTeX bibliography (24 verified citations)
- `figures/` — All 6 publication-grade figures referenced in `main.tex`

## How to Compile
### Option 1: Overleaf (Recommended — 1-click)
1. Upload `CS277_Final_Report_Overleaf.zip` (or the entire `report/` folder) directly to [Overleaf](https://www.overleaf.com).
2. Set compiler to `pdfLaTeX` (default) and main document to `main.tex`.
3. Click **Recompile** (Overleaf includes the official `acmart` class and `ACM-Reference-Format` bibliography style out of the box).

### Option 2: Local TeX Live (`>= 2020`)
```bash
cd report
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```
