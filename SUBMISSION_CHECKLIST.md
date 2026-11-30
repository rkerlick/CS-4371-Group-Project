# CS 4371 code submission checklist

Checked against **Project Rubric_Fall2026.pdf**, pages 2-3, and the supplied AI audit template. The group-project slides list tentative weights. The final rubric gives the allocations below.

| Rubric item | Submission evidence |
|---|---|
| Project Code, 10 points for readable, commented code | The benchmark implementation and dataset are preserved. The demo uses the existing loss database, synthetic stream, and low-loss filter. |
| Project Code, 10 points for setup, functionality, limits, and research lineage | The [README](README.md) provides clone/build instructions, preserves the original results and explanations, and links the research lineage. [AI audit entries 2-7](AI_AUDIT.md#log) document the citation checks. |
| Project Code, 5 points for included data, reproducibility, and team audit | The dataset is tracked. The [archive](reproducibility/README.md) contains 28 benchmark results and run provenance. The [team audit](AI_AUDIT.md) distinguishes human confirmation from automated checks. The Quanta Correspondent's AI use and verification status are pending role-owner confirmation. This follow-up does not block submission. |
| Project Demo, Tasks 4-6 | The terminal demo exercises the actual lightweight components and prints archived results. The [offline dashboard](presentation/README.md) visualizes those results. The README explains the security question and limitations, and the [audit summary](AI_AUDIT.md#end-of-semester-summary) identifies two AI failures and what caught them. Presentation delivery is separate. |

Run the demo from the repository root after installation:

```powershell
.\.venv\Scripts\python.exe -B '.\Original Code\demo.py'
```

See the [submission verification record](VERIFY_SUBMISSION.md) for completed checks, both merged commits, and remaining audit coverage. The proposal, Quanta presentation, peer forms, and course-portal submission are separate from this repository review.
