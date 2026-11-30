# Adaptive NAD presentation

Open [index.html](index.html) in a browser. It contains the charts, replay controls, and the verified archived data used by the dashboard. You can copy just this HTML file to another computer and open it directly. The viewer works offline and runs without Python, PyTorch, training, a checkpoint, or a local server.

Select **Presentation mode** for the projector layout. Use **Play**, **Pause**, and **Restart** to replay the archived batches.

## Rebuild from the archive

Keep this directory in the repository alongside `reproducibility/`. From the repository root, use Python 3.11 or newer with its standard library:

```powershell
python -B .\presentation\build_demo.py
Invoke-Item .\presentation\index.html
```

The builder verifies the repository's experiment archive before embedding the chart data. Metrics come from the archived evidence, including FAR and MDR recalculated from confusion counts. `dashboard.template.html` is the builder's template. Open `index.html` for the populated dashboard.
