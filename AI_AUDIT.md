# AI_AUDIT - Team AI Verification Log

**CS 4371 Computer System Security, Fall 2026**

- **Team name / number:** Group 7
- **Paper:** [Adaptive NAD: Online and Self-adaptive Unsupervised Network Anomaly Detector](https://arxiv.org/abs/2410.22967)
- **AI assistant(s) used:** ChatGPT (GPT-5.6 Sol), Claude (Opus 5.5)

## Team Roles

- **Reviewer:** Priyanka Karki
- **Student Researcher:** Jalen Stewart
- **Reproducibility Checker:** Ryan Kerlick
- **Archaeologist:** Surendra Bikram Khatri
- **Quanta Correspondent:** Shriya Lama

## How to use this log

AI use in this project is required, not banned. Every AI output the team relies on - a claim repeated, a citation included, code committed, or an idea adopted - should appear here as one row, whether or not it turned out to be correct. Throwaway drafts or outputs that were discarded without being used do not need to be logged.

Keep one log for the team in the root of the GitHub repository and update it as the project progresses rather than rebuilding it at the end.

## Categories

| Code | Category |
|---|---|
| **FC** | Fabricated citation (paper, author, or venue that does not exist or does not say what was claimed) |
| **NA** | Nonexistent API or function (library, method, flag, or parameter that does not exist) |
| **MR** | Misstated result (real source, but the number, finding, or claim is wrong) |
| **CW** | Code runs but is wrong (executes without error, output is incorrect) |
| **OC** | Overclaim (true in a narrow case, stated as general) |
| **OK** | Verified correct (the output survived verification) |

## Log

| # | Date | Role | What the AI claimed or produced | Category | Verified? | How you checked it | Team member |
|---:|---|---|---|:---:|:---:|---|---|
| 1 | 10/05/2026 | Reproducibility Checker | Suggested a project plan of first establishing an Adaptive NAD baseline, then introducing controlled poisoned samples, adding a filtering defense, and comparing the results. | **OK** | Partially | Compared the plan with the paper's online update process. The poisoning and filtering experiments still need to be implemented and tested. | Ryan Kerlick |
| 2 | 11/21/2026 | Archaeologist | Named Kingma & Welling, "Auto-Encoding Variational Bayes" (arXiv:1312.6114, 2013) as the older paper Adaptive NAD's model is built on. | **OK** | Yes | arXiv:1312.6114 exists. Adaptive NAD v6 Sec. 2.3 says NAD is "adapted from VAE [18]" and ref. [18] is this paper. `model.py` `loss_function` is the VAE loss (MSE + KL). | Surendra Bikram Khatri |
| 3 | 11/21/2026 | Archaeologist | Named AOC-IDS (Zhang et al., IEEE INFOCOM 2024) as the closest online predecessor of Adaptive NAD. | **OK** | Yes | v6 cites AOC-IDS [35] as online pseudo-label work, says "Following the experimental setup in [35]" for NSL-KDD, and uses it as a baseline. Crossref: DOI 10.1109/INFOCOM52122.2024.10621346. | Surendra Bikram Khatri |
| 4 | 11/21/2026 | Archaeologist | AI summary of the paper's references gave AOC-IDS's pages as "pp. 1-10". | **MR** | No | Crossref record for the INFOCOM 2024 paper shows pp. 581-590. Used the Crossref pages. | Surendra Bikram Khatri |
| 5 | 11/21/2026 | Archaeologist | Reported two newer papers citing Adaptive NAD: MRMamba (IEEE IoT Journal, 2025) and MVC-IDF (EEISS 2026). | **OK** | Yes | Crossref reference lists: MRMamba ref51 and MVC-IDF ref19 are both "Adaptive NAD: Online and self-adaptive unsupervised network anomaly detector". MRMamba uses it as baseline "NAD [51]". | Surendra Bikram Khatri |
| 6 | 11/21/2026 | Archaeologist | AI summary of citation contexts said MVC-IDF's citing sentence "does not mention NAD" and that neither citing paper describes Adaptive NAD. | **MR** | No | Raw Semantic Scholar API JSON shows MVC-IDF's sentence describes Adaptive NAD's two-layer architecture and dynamic thresholding; Crossref confirms its ref. [19] is Adaptive NAD. | Surendra Bikram Khatri |
| 7 | 11/21/2026 | Archaeologist | Said the latest arXiv version is v6 (9 Jun 2026; Yuan, Huang, Wu), which replaced CIC-DoHBrw-2020 with NSL-KDD and changed the headline metric from SPAUC to FAR and latency. | **OK** | Yes | Compared the arXiv submission history (v1-v6) and the v4 and v6 abstracts. | Surendra Bikram Khatri |
| 8 | 11/21/2026 | Archaeologist | Code review of the authors' repo: `LossDatabase.py` missing, 7 of 9 imported loaders missing, `supervised_data` undefined (NameError, RF never trained), `df.mean()` crash on new pandas. | **OK** | Yes | pyflakes + reading `main.py`; matches GitHub issue #1 "Missing LossDatabase". Confirmed by running the repaired code on the real CIC-Darknet2020 CSV (11/23); the same issues are the team's Step 1 fixes. | Surendra Bikram Khatri |

## End-of-semester summary

*Fill in before the final demo.*

- **Total AI outputs logged:** ______
- **Verified correct:** ______
- **Failed verification:** ______

### The two most consequential AI failures

**Failure 1:**  

**Failure 2:**  

### Which verification habit saved your team the most time?

_To be completed before the final demo._
