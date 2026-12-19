# Free Scientific Publishing Guide

**Target Work:** *Multiple Scattering from Scratch* (`v1.1.0`) — 3 executable Jupyter Book chapters, 3 derivation appendices, 43 verified BibTeX references, a 181-page PDF (11.05 MB), and a companion Python package (currently named `pyms`).

**Verification Date:** December 2026. Always check each venue page before submission because fees and index rules can change.

**Scope Note:** Every item marked **Unverified** lacks public confirmation in the sources checked for this guide.

---

## 1. Executive Summary

You can publish this book and its code for **$0** with full academic credibility. Do not pay Book Processing Charges (BPCs) of $13,000–$16,000 USD to commercial presses. Do not reply to unsolicited vanity-press emails.

The strongest zero-cost path splits the project into three linked scholarly outputs:

1. **Archive the release** on **Zenodo** (permanent DataCite DOI) and **HAL** (European open archive with Software Heritage SWHID for code).
2. **Post the LaTeX lecture notes** on **arXiv** (`physics.comp-ph`, cross-list `cond-mat.mtrl-sci` or `physics.ed-ph`).
3. **Submit for peer review** to **SciPost Physics Lecture Notes** (book/lecture notes), **JOSE** (executable Jupyter Book), and **JOSS** (companion Python package).

This stack costs **$0** to publish and **$0** to read. Authors keep copyright under open licenses.

---

## 2. Complete Comparison Matrix

| Venue / Platform | Official URL | Type | Author Fee | Reader Fee | Peer Review | Identifiers | Key Indexing | License | Fit for This Project |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **SciPost Physics Lecture Notes** | https://scipost.org/submissions (portal) | Diamond OA journal | **$0** | **$0** | Peer-witnessed refereeing by Editorial College Fellows | Crossref DOI (`10.21468/SciPostPhysLectNotes`), ISSN `2590-1990`, no ISBN | DOAJ (with DOAJ Seal), Scopus, CLOCKSS, Google Scholar, INSPIRE-HEP; WoS **Unverified** (flagship *SciPost Physics* is in ESCI) | Author keeps copyright; CC BY (check journal default; CC BY / CC BY-SA in DOAJ) | **Excellent** for the LaTeX lecture notes PDF |
| **JOSE** (Journal of Open Source Education) | https://jose.theoj.org | Diamond OA journal | **$0** | **$0** | Open, checklist-driven GitHub review | Crossref DOI, ISSN `2577-3569`, no ISBN | Crossref metadata; **not** in DOAJ (verified); Scopus/WoS **Unverified** | CC BY 4.0 | **Excellent** for the executable Jupyter Book |
| **JOSS** (Journal of Open Source Software) | https://joss.theoj.org | Diamond OA journal | **$0** | **$0** | Open, checklist-driven GitHub review | Crossref DOI (`10.21105/joss.#####`), ISSN `2475-9066`, no ISBN | DOAJ, Crossref; WoS/Scopus historically excluded or limited | CC BY 4.0 | **Excellent** for the companion Python package (after rename) |
| **Open Book Publishers (OBP)** | https://www.openbookpublishers.com | Non-profit OA book press (Cambridge, UK) | **$0 mandatory** (voluntary grant support accepted) | **$0** digital (low-cost print sold) | Rigorous review by at least 2 independent experts | ISBN (print/digital) + DOI | DOAB, OAPEN | Author keeps copyright; CC BY (or stricter CC option) | **Low scope fit** (HSS focus; Mathematics series exists, pure physics outside core scope) |
| **LibreTexts Physics** | https://phys.libretexts.org | OER platform (UC Davis / US DOE-backed) | **$0** general use (LibreNet fee for >5 custom institutional books) | **$0** online (near-cost Lulu.com print) | Community/faculty curation; not journal refereeing | No automatic ISBN on custom remixes; ISBN pathway **Unverified** | LibreTexts catalog; Google Scholar/DOAB **Unverified** | CC licenses (no-ND preferred for remixing) | **Good** secondary hosting with browser JupyterHub |
| **Open Textbook Library (UMN)** | https://open.umn.edu/opentextbooks | Open textbook directory | **$0** | **$0** | Post-inclusion faculty rubric reviews (~70% reviewed) | Links to existing URL/PDF/EPUB; no ISBN minted | UMN / Open Education Network library catalogs | CC or GNU without `ND` (CC BY recommended) | **Later stage** (needs multi-institution use or society affiliation) |
| **DOAB & OAPEN** | https://www.doabooks.org and https://www.oapen.org | Global OA book index & hosting library | **$0** per-title fee (institutions pay optional membership) | **$0** | Requires documented external peer review by publisher | Displays publisher ISBN/DOI | Library discovery feeds worldwide | Open license (e.g., CC BY) | **Indirect** (requires eligible academic publisher; not for self-published PDFs) |
| **arXiv** | https://arxiv.org | Preprint / lecture-notes server | **$0** | **$0** | Moderation (not formal peer review) | arXiv ID (no native DOI; links external DOI) | Google Scholar, INSPIRE-HEP, ADS/Scopus (partial) **Unverified** | Non-exclusive arXiv license + optional CC BY 4.0 (irrevocable per version) | **Excellent** (submit as lecture notes, not commercial textbook) |
| **HAL** (CNRS / Inria / CCSD) | https://hal.science | French/European national open archive | **$0** | **$0** | Moderation (not formal peer review) | HAL-ID (no native DOI; links external DOI) + SWHID for code | OpenAIRE, Google Scholar, French national research portals | CC BY recommended for text; CC0 metadata; OSI license required for code | **Excellent** for Europe/France and Software Heritage archival |
| **Zenodo** (CERN / OpenAIRE) | https://zenodo.org | Open-access repository | **$0** | **$0** | None (archive only) | DataCite DOI + Concept DOI (versioned) | DataCite, OpenAIRE | Author selects (MIT/BSD code, CC BY 4.0 book, CC0 data) | **Mandatory** for permanent book PDF + code release DOIs |
| **Traditional Presses** (Springer, CUP, IOP, CRC Press) | Publisher websites (see Section 8) | Commercial / university presses | **$0** (traditional, reader-pays) **or** high BPC for Gold OA (see Section 8) | Readers/libraries pay (unless Gold OA BPC paid) | Formal editorial + external peer review | ISBN + DOI | Major catalogs (Scopus/WoS coverage varies by series) | Copyright transfer or exclusive license (traditional) | **Contrast only** — slows updates and locks code/book access |

---

## 3. Peer-Reviewed Diamond Open Access Journals

### 3.1 SciPost Physics Lecture Notes

SciPost operates on a **Diamond Open Access** model. Authors pay **$0** and readers pay **$0**. There are no submission fees, no APCs, and no page charges.

* **ISSN:** `2590-1990` (online).
* **DOI prefix:** `10.21468/SciPostPhysLectNotes` (Crossref).
* **Peer review:** SciPost uses **peer-witnessed refereeing** managed by Editorial College Fellows. Review reports stay transparent and publicly linked to the submission.
* **Indexing:** Indexed in **DOAJ** (with the **DOAJ Seal**), **Scopus**, **Google Scholar**, and **INSPIRE-HEP**. Long-term archiving runs through **CLOCKSS**. Web of Science status for *SciPost Physics Lecture Notes* specifically is **Unverified** (flagship *SciPost Physics* is in ESCI).
* **License:** Authors keep copyright. Articles use Creative Commons licenses (check the current submission form; DOAJ lists CC BY / CC BY-SA options).
* **Scope:** Publishes didactic, graduate-level and research-level lecture notes and tutorials across experimental, theoretical, and computational physics.

**Submission workflow (arXiv first):**

1. Prepare the manuscript with LaTeX (SciPost recommends its `SciPost.cls` template, `10pt` font, `doi` package, and `hyperref` package).
2. Upload the LaTeX source bundle to arXiv first.
3. Add `"Submission to SciPost"` to the arXiv Comments field.
4. Wait for arXiv announcement and record the arXiv ID.
5. Open https://scipost.org/submissions and select **SciPost Physics Lecture Notes**.
6. Enter the arXiv ID so the form imports metadata automatically.
7. Add the physics domain, specialties, and optional referee suggestions.

> **Important:** *Multiple Scattering from Scratch* uses `book/myst.yml` to export LaTeX via `plain_latex_book` to `book/_build/tex/`. Port that LaTeX output into `SciPost.cls` before uploading to arXiv. Confirm that the title and framing present the work as self-contained graduate **lecture notes** rather than a commercial textbook.

---

### 3.2 JOSE — Journal of Open Source Education

JOSE (`https://jose.theoj.org`) is a volunteer-run sibling journal to JOSS under the Open Journals umbrella. It publishes "coding to learn" materials.

* **Author and reader cost:** **$0** (no submission fee, no APC, no paywall).
* **ISSN:** `2577-3569`.
* **DOI:** Crossref DOI minted after acceptance. Authors also archive a snapshot (for example, on Zenodo) to attach a permanent archive DOI.
* **License:** **CC BY 4.0**.
* **Indexing:** Metadata goes to Crossref and the JOSE archive. JOSE is **not** currently indexed in DOAJ (verified against `doaj.org`). Scopus and Web of Science status is **Unverified**.
* **Review:** Open, checklist-driven peer review run on GitHub. Reviewers check usability, documentation, open-source license, and pedagogical value. Timelines depend on volunteer reviewer availability.

**Scope fit:** JOSE accepts reusable computational learning modules such as Jupyter notebooks and open-source educational software tools. Plain slides, syllabi, or standalone PDF lecture notes alone do not qualify. Your executable 3-chapter Jupyter Book plus derivation appendices fits directly.

**Submission workflow:**

1. Place all book files and code under OSI/CC open licenses in a public GitHub repository.
2. Create a short Markdown paper (`paper.md`) that describes learning objectives, instructional design, and statement of need.
3. Archive a tagged GitHub release on Zenodo to get a repository DOI.
4. Submit `paper.md` and the repository URL through the JOSE GitHub submission portal at https://jose.theoj.org.

---

### 3.3 JOSS — Journal of Open Source Software

JOSS (`https://joss.theoj.org`) peer-reviews **research software**, not textbooks or notebooks. Submit the companion Python package to JOSS only as a separate paper from JOSE.

* **Author and reader cost:** **$0** (no submission fee, no APC, no paywall).
* **ISSN:** `2475-9066`.
* **DOI:** Crossref DOI (`10.21105/joss.#####`) plus linked Zenodo software archive DOI.
* **License:** **CC BY 4.0** for the paper; OSI-approved open-source license required for the software repository.
* **Indexing:** Indexed in **DOAJ** and **Crossref**. Commercial citation databases (Web of Science Core Collection, Scopus) have historically excluded or limited JOSS coverage.
* **Review:** Open, checklist-driven GitHub peer review covering installation, automated tests, documentation, functionality, and statement of need.

**Scope rules for JOSS:**

* The software must have a clear research application (solving photoelectron diffraction multiple-scattering problems qualifies).
* The paper (`paper.md`) must describe software architecture and need, **not** new scientific results.
* The repository must stay publicly browsable with an open issue tracker that needs no payment.
* Do **not** submit standalone notebooks or teaching-only scripts to JOSS (send those to JOSE).

> **Caution:** Do not duplicate the exact same text between JOSE and JOSS. Submit the **educational book** to JOSE and the **research solver package** to JOSS.

---

## 4. Non-Profit Open Access Book Press: Open Book Publishers (OBP)

Open Book Publishers (`https://www.openbookpublishers.com`) is a scholar-led, non-profit OA book publisher in Cambridge, UK.

* **Author fee:** **$0 mandatory BPC**. OBP runs on a "freemium" model funded by library memberships, low-cost print sales, and optional grants. Lack of funding never blocks acceptance.
* **Peer review:** Editorial team and series board screen proposals. Independent subject experts (at least 2) peer-review full manuscripts.
* **Identifiers:** Assigns **ISBNs** for print/digital editions and **DOIs** for books and chapters.
* **Indexing:** Indexed in **DOAB** and hosted in **OAPEN**.
* **License:** Authors keep copyright. Books carry Creative Commons licenses (typically **CC BY**; authors can pick stricter CC options).
* **Workflow:** Complete the OBP Book Proposal Form on their website and send it to the Managing Director.

> **Warning — Scope Limitation:** OBP focuses primarily on the **Humanities and Social Sciences**. It maintains an *OBP Series in Mathematics* for classroom and transition-to-university texts, and accepts cross-disciplinary projects. Pure physics monographs and hard-science textbooks generally fall **outside** OBP core scope. OBP also rejects unrevised PhD dissertations. Ask OBP before writing a full tailored proposal if you want to explore fit.

---

## 5. Open Textbook Platforms: LibreTexts Physics

LibreTexts (`https://phys.libretexts.org`) is a UC Davis and US Department of Education-backed Open Educational Resources (OER) platform.

* **Cost:** **$0** for readers online and **$0** for faculty authoring general-use textbooks. Institutions get up to 5 custom textbooks free; heavier customization uses optional **LibreNet Consortium** memberships.
* **Jupyter / Binder integration:** Supports **Jupyter Notebooks / JupyterHub** embedded directly in textbook pages so students run Python simulations in a browser without local setup.
* **Print-on-demand:** Connects to **Lulu.com** via an automated API. Readers buy softcover print copies near manufacturing cost (plus shipping and a small maintenance fee). Very large books (roughly >800 pages) need splitting; this 181-page book fits easily.
* **ISBN:** LibreTexts does **not** automatically assign commercial ISBNs to every remixed/custom text. Any formal ISBN pathway is **Unverified**.
* **Licensing:** Uses Creative Commons licenses (such as CC BY or CC BY-NC) with built-in **Auto-Attribution** tracking. Avoid `NC` if you want unrestricted educational reuse and commercial print options.

**Best use here:** Host a free mirror on `phys.libretexts.org` after your GitHub Pages and Zenodo releases are live, if you want US undergraduate/graduate course discovery and near-cost Lulu print copies.

---

## 6. Library Discovery & Indexing: Open Textbook Library, DOAB, and OAPEN

These three services make free books discoverable in university libraries worldwide. None charges authors a per-title listing fee.

### 6.1 Open Textbook Library (University of Minnesota)

* **URL:** https://open.umn.edu/opentextbooks
* **Cost:** **$0** to list and **$0** to read.
* **Inclusion rules:**
  1. Open license (CC or GNU) with **no** `ND` (No Derivatives) clause. CC BY is recommended.
  2. Complete textbook in at least one portable format (PDF or EPUB).
  3. Covers a full quarter or semester course.
  4. Either used at multiple higher-education institutions **or** affiliated with a higher-education institution, scholarly society, or professional organization.
  5. Original work (not a minor derivative of another textbook).
* **Review:** Faculty from Open Education Network member institutions post rubric-based reviews (accuracy, clarity, modularity, comprehensiveness). Roughly 70% of listed books carry reviews.

> **Reality check:** Wait until the book has institutional affiliation, society backing, or multi-university course adoption before submitting to the Open Textbook Library.

### 6.2 DOAB and OAPEN

* **URLs:** https://www.doabooks.org (directory) and https://www.oapen.org (full-text hosting library).
* **Cost:** **$0** direct per-title indexing fee. Open infrastructure runs on optional tiered library/university memberships (roughly $3,400–$6,200 USD/year for large high-income universities, **not** paid by authors).
* **Inclusion rules:**
  1. Academic scholarly work with documented, independent **external peer review**.
  2. Immediate free online access with **no** login or registration barrier.
  3. Open license (such as CC BY).
  4. Dedicated publisher website (`HTTPS`) listing physical address, contact details, editorial board, and peer-review policy.
  5. OAPEN full-text hosting also needs ONIX/Thema metadata compliance.

> **Key takeaway:** Self-published GitHub PDFs cannot enter DOAB or OAPEN directly. To appear in DOAB/OAPEN, publish through a qualifying open-access press (for example, OBP if in scope, or an institutional university press with Diamond OA).

---

## 7. Free Open Archives & Permanent DOIs

### 7.1 arXiv

* **URL:** https://arxiv.org
* **Cost:** **$0**.
* **Relevant categories:**
  * `physics.comp-ph` (Computational Physics — primary fit)
  * `cond-mat.mtrl-sci` (Materials Science — strong cross-list for surface/photoelectron physics)
  * `physics.ed-ph` (Physics Education — optional cross-list if pedagogy is emphasized)
* **Identifiers:** Assigns an **arXiv ID** (not a DOI). Once SciPost or another journal accepts the paper, add the publisher **DOI** and `Journal-ref` to link the records.
* **License:** Non-exclusive arXiv distribution license plus optional **CC BY 4.0**. License choice is **permanent and irrevocable** per version.
* **Submission rules:** Submit compiled LaTeX source files (not just a PDF). Check moderation scope carefully.

> **Warning — Lecture Notes vs. Textbook:** arXiv **accepts lecture notes**, pedagogical overviews, and graduate tutorials of clear value to researchers. arXiv generally **rejects full commercial-style textbooks**, standalone slides, syllabi, and undergraduate homework sets. Frame the manuscript as computational-physics lecture notes and submit the `SciPost.cls` LaTeX source.

### 7.2 HAL (CNRS / Inria / CCSD — France & Europe)

* **URL:** https://hal.science
* **Cost:** **$0**.
* **Scope:** Accepts lecture notes, textbooks, monographs, preprints, theses, datasets, and **software source code**. Widely required or recognized across CNRS, Inria, and French/European universities.
* **Identifiers:** HAL does **not** mint DOIs natively. It assigns a persistent **HAL-ID** (for example, `hal-XXXXXXXX`) and stores any external DOI (from Zenodo, SciPost, JOSE, or JOSS).
* **Software Heritage link:** Source code deposited via HAL under a free/open-source license (no embargo) archives into **Software Heritage** and receives an intrinsic **SWHID** (`swh:1:dir:...`). Include `README`, `LICENSE`, and `AUTHORS` files.
* **License:** CC BY recommended for text; HAL metadata uses **CC0**; software must use an OSI/free license.

### 7.3 Zenodo (CERN / OpenAIRE)

* **URL:** https://zenodo.org
* **Cost:** **$0**.
* **Identifiers:** Mints a permanent **DataCite DOI** for every release **and** a **Concept DOI** that always resolves to the latest version.
* **GitHub integration:** Connect the GitHub repository once in Zenodo settings. Each new GitHub Release automatically archives a ZIP snapshot and mints a DOI.
* **Storage limits:** **50 GB per record** default (maximum 100 files per record; expandable up to 200 GB through quota request). This project (11.05 MB PDF + ~2.7 MB experimental data + ~14 MB notebooks + code) sits far below the limit.
* **Indexing:** Metadata registers automatically with **DataCite** and **OpenAIRE**.
* **Best practice:** Create **two** linked Zenodo records (or one GitHub-release record plus the compiled PDF uploaded as an extra file on the same release) so both the book PDF and exact code version stay permanently citable.

---

## 8. Traditional Academic Presses: Honest Cost & Control Contrast

Traditional presses offer **two** different contracts. Do not confuse them with Diamond Open Access.

| Model | Author Pays | Reader / Library Pays | Copyright | Example Terms |
| :--- | :--- | :--- | :--- | :--- |
| **Diamond Open Access** (SciPost, JOSE, JOSS, OBP) | **$0** | **$0** | Author keeps copyright (CC BY) | Free globally, remixable, fast updates |
| **Traditional Reader-Pays** (royalty contract) | **$0** | High retail/library price | Often transferred or exclusive | Modest royalties (typically ~5–12% of net receipts) |
| **Commercial Gold Open Access** (BPC) | **$7,925–$16,230+ USD** (excl. tax) | **$0** | Usually CC BY / CC BY-NC | Same open access as Diamond OA, at high cost |

Verified public pricing examples (excluding local VAT / sales tax):

* **Springer Nature** (including *Lecture Notes in Physics*):
  * Traditional contract: **$0** author fee; net-receipts royalty (~5–12% typical, low net payout on specialized texts).
  * Gold OA monographs: starting at **$15,380 USD** / **€13,365 EUR** (approx. £11,335 GBP).
  * Contributed volumes: starting at **$16,230 USD** / **€14,100 EUR**.
  * Short-format (*Springer Briefs* / *Palgrave Pivots*): starting at **$9,130 USD** / **€7,990 EUR**.
  * Proceedings: starting at **$7,925 USD** / **€6,890 EUR**.
  * Single OA chapter (up to 40 pp): starting at **$3,130 USD** / **€2,490 EUR**.
* **Cambridge University Press (CUP):**
  * Traditional contract: **$0** author fee; royalty contract.
  * Gold OA monograph (up to 120,000 words and 85 figures): **£10,500 GBP** / **$13,000 USD** / **€12,000 EUR** (+ £60 / $75 / €70 per extra 1,000 words).
  * *Cambridge Elements* (short-form): **£6,000 GBP** EPC.
* **IOP Publishing:**
  * Proposal submission and traditional contract: **$0** author fee; net-receipts royalty negotiated per contract.
  * Public fixed book BPC schedule: **Unverified** (handled case-by-case or via institutional agreement; ask a commissioning editor).
* **CRC Press / Taylor & Francis:**
  * Traditional contract: **$0** author fee; royalty contract.
  * Gold OA book BPC: historically ~**£10,000 GBP**; exact current fee quoted case-by-case (**Unverified** as a fixed public rate).

**Honest trade-off:** Traditional reader-pays contracts cost you **$0** and add brand recognition plus print library distribution. However, they lock the text behind a paywall and often restrict posting updated executable notebooks or full PDFs. Only pick a traditional press if a specific library print deal outweighs open global access.

---

## 9. Predatory & Vanity Press Red-Flag Checklist

Reject any publisher that triggers **two or more** items on this list.

### Known Vanity-Press Traps to Ignore

* **OmniScriptum** and imprints: **LAP Lambert Academic Publishing**, **Scholars' Press**, **VDM Verlag**, **Editions Universitaires Européennes**, **Morebooks**.
* National academic evaluations (such as the Norwegian Scientific Index) explicitly refuse to recognize OmniScriptum imprints as scholarly publishers.

### Concrete Red Flags

- [ ] **Unsolicited flattery emails:** Automated messages praising your thesis, arXiv post, or GitHub repo scraped from the web.
- [ ] **No real peer review:** Promises to print your raw PDF "as is" within days or weeks without referee reports.
- [ ] **Fake legitimacy via ISBNs:** Claims that assigning an ISBN proves academic quality. *(Fact: anyone can buy commercial ISBNs; an ISBN never proves peer review.)*
- [ ] **"Free" publishing with overpriced POD:** Charges $0 upfront but prices low-quality print-on-demand books very high so almost nobody buys them.
- [ ] **Worthless royalties:** High payout thresholds or royalties paid only as store vouchers.
- [ ] **Exclusive copyright grab:** Requires exclusive rights over your PDF, blocking you from later publishing revised chapters in SciPost, a university press, or peer-reviewed journals.
- [ ] **Missing transparency:** No clear editorial board of recognized physicists, no physical address, no peer-review policy, or no listing in DOAJ / DOAB / COPE / national indexes.
- [ ] **Pressure tactics:** Short deadlines ("accept within 7 days for our next catalog").

**Rule:** Never sign an exclusive contract after an unsolicited email. Check the press in **DOAB** (books), **DOAJ** (journals), and ask your university librarian or department mentor.

---

## 10. Recommended Zero-Cost Scientific Launch Stack

### Day 1 — Package Hygiene & Live Website ($0)

1. Rename the Python package distribution (and import name if desired) to avoid namespace collisions (see Section 11).
2. Add dual licensing (`LICENSE` for code + text), `AUTHORS`, and `CITATION.cff`.
3. Verify third-party dataset redistribution rights in `data/experiments/MANIFEST.json`.
4. Enable GitHub Pages with a GitHub Actions workflow that builds `book/` via `mystmd build --html`.
5. Push clean tag `v1.2.0` (or final renamed release tag) to GitHub.

### Week 1 — Permanent Archival & Preprint ($0)

6. Connect the GitHub repository to **Zenodo** (`zenodo.org`) and publish the release to mint a **DataCite DOI** and **Concept DOI**. Upload `Multiple_Scattering_from_Scratch.pdf` (181 pages) to the release record.
7. Add the Zenodo DOI to `CITATION.cff` and `README.md`.
8. Deposit the lecture notes PDF **and** the software repository reference on **HAL** (`hal.science`) to receive a **HAL-ID** and archive the source code in **Software Heritage** (`SWHID`).
9. Port `book/_build/tex/` into the `SciPost.cls` template, verify all 43 BibTeX DOIs compile cleanly, and upload the LaTeX bundle to **arXiv** (`physics.comp-ph`, cross-list `cond-mat.mtrl-sci`, add `"Submission to SciPost"` in Comments).

### Month 1 — Peer-Reviewed Submissions ($0)

10. Submit the arXiv preprint to **SciPost Physics Lecture Notes** (`scipost.org/submissions`).
11. Submit the executable Jupyter Book (`paper.md` + GitHub repo + Zenodo DOI) to **JOSE** (`jose.theoj.org`).
12. *(Optional separate track)* Submit the standalone Python multiple-scattering research solver (with full tests, docs, and benchmarks) to **JOSS** (`joss.theoj.org`).

### Month 3–6 — Course Distribution & Library Indexing ($0)

13. Update the arXiv and HAL records with the final accepted **SciPost**, **JOSE**, and **JOSS** DOIs.
14. Mirror the HTML textbook onto **LibreTexts Physics** (`phys.libretexts.org`) if you want browser-based JupyterHub access and near-cost Lulu.com print copies.
15. Ask a collaborating university department or scholarly society to adopt or affiliate the book. Once adopted or affiliated, submit to the **Open Textbook Library** (`open.umn.edu/opentextbooks`).
16. *(Optional)* Only if you want a commercial print edition later, check whether your open-license strategy permits non-exclusive print-on-demand (for example, Lulu.com directly under CC BY) without signing away rights.

---

## 11. Pre-Submission Checklist for This Repository

Audit verified against `/home/mohammed/Desktop/My_Books/multiple-scattering-from-scratch` at tag `v1.1.0`.

### 11.1 Package Naming Conflict (`pyms` -> Rename Before PyPI)

- [ ] **Rename `pyms` in `pyproject.toml` (line 6), `src/pyms/`, `tests/`, `book/`, and `README.md`.**
  * **Verified collisions:**
    1. `py-ms` already exists on PyPI (`pip install py-ms`, microservices) and uses `import pyms`.
    2. `py_multislice` (`https://github.com/HamishGBrown/py_multislice`) is a GPU-accelerated PyTorch multiple-scattering electron-microscopy package that **also** imports as `pyms`.
    3. `pymassspec` historically used `pyms` for mass spectrometry.
  * **Action:** Pick a unique, unambiguous physics name (for example, `pyped-ms`, `pedms`, `mspec-py`, or `scattpy` — check PyPI availability first).
  * **Note:** Verify `pip install -e .`, `pytest`, and all 3 chapter notebooks execute cleanly after the rename.

### 11.2 Licensing, Authorship, and Citation Files (Currently Missing)

- [ ] **Create `LICENSE`** (currently missing from repo root).
  * Recommended dual license: **MIT** or **BSD-3-Clause** for `src/` code, and **CC BY 4.0** for `book/` prose, figures, and PDF.
  * State the dual license clearly in `LICENSE`, `README.md`, and `book/intro.md`.
- [ ] **Create `AUTHORS`** (currently missing from repo root; required by HAL -> Software Heritage archival).
- [ ] **Create `CITATION.cff`** (currently missing from repo root).
  * Include title, authors, ORCIDs, version, license, repository URL, and (once minted) the Zenodo **Concept DOI**. GitHub displays an automatic "Cite this repository" button from this file.
- [ ] **Audit `data/experiments/` licensing (`MANIFEST.json`, ~2.7 MB across 7 data files).**
  * Confirm each published experimental dataset (`co_adachi2012.npz`, `sbag111_cruguel1997.npz`, `phd_hoeft2003_osterwalder1995.npz`, `mos2_bana2018.npz`, `ag001_liang2018.npz`, `au2sn_hochhaus2025.npz`, `community_benchmarks.json`) allows redistribution under its source license or cite the original DOI and exclude restricted raw arrays if needed.

### 11.3 GitHub Pages & Repository Polish (Currently Missing `.github/`)

- [ ] **Create `.github/workflows/book.yml`** to build `book/` (`mystmd build --html`) and deploy automatically to GitHub Pages. (No `.github/` directory exists yet.)
- [ ] **Add a CI test workflow** (`.github/workflows/tests.yml`) running `pytest` on CPU (required for strong JOSS/JOSE review scores).
- [ ] **Enable GitHub Issues** and make sure the repository is public without login gates (mandatory for JOSS and JOSE).
- [ ] **Add Zenodo, license, CI, and live-book badges** to `README.md`.

### 11.4 Zenodo DOI Release

- [ ] Link the GitHub repo at https://zenodo.org/account/settings/github/.
- [ ] Attach `Multiple_Scattering_from_Scratch.pdf` (currently **181 pages, 11.05 MB**) as a release asset on GitHub **or** upload it directly to the Zenodo draft.
- [ ] Publish the GitHub release to mint the DataCite DOI and Concept DOI.
- [ ] Record both DOIs in `CITATION.cff` and `README.md`.

### 11.5 arXiv LaTeX Bundle & SciPost Prep

- [ ] Export the book LaTeX via `book/myst.yml` (`exports: format: tex, template: plain_latex_book, output: _build/tex`). Remember `book/_build/` is in `.gitignore`.
- [ ] Port the exported `.tex` source into the official `SciPost.cls` template (`10pt`, `doi` package, `hyperref` package).
- [ ] Check all **43 BibTeX entries** in `book/references.bib` render with active DOIs and zero undefined citations.
- [ ] Confirm all figures are vector PDF/EPS or high-DPI PNG embedded cleanly with relative paths (no absolute local paths).
- [ ] Compile the bundle locally to verify zero LaTeX errors and test that total upload size meets arXiv limits.
- [ ] Include `"Submission to SciPost"` in the arXiv Comments field and select **CC BY 4.0**.
- [ ] Submit the arXiv ID to SciPost Physics Lecture Notes at https://scipost.org/submissions.

### 11.6 JOSE / JOSS Submission Papers

- [ ] For **JOSE**: write `paper.md` (with `paper.bib` and learning objectives) describing the 3 chapters, 3 appendices, and live notebooks. Verify every notebook (`ch01_beginner.ipynb`, `ch02_intermediate.ipynb`, `ch03_advanced.ipynb`) runs top-to-bottom in a clean virtual environment.
- [ ] For **JOSS** (optional separate paper): write `paper.md` covering package architecture, four-verb API, CPU/GPU parity, physics-law verification, and comparison against MsSpec/EDAC/MSCD/FEFF10. Include installation instructions, API reference, and automated test coverage.
- [ ] Confirm no unpublished external data or private paths remain inside any notebook or script.
