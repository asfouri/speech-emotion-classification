# Voxora

A local interface for the trained RidgeClassifier in the parent project. The page uses the existing extractor and saved model directly. It does not modify the training files or save predictions to the evaluation reports.

## Start

From the project root in PowerShell, run

```powershell
.\ui\start.ps1
```

The launcher uses the existing virtual environment and opens [Voxora](http://127.0.0.1:8765/). Keep the terminal open. Press Ctrl+C to stop the server.

With the project environment activated, an alternative is `python ui/app.py --open`. For another port, add `--port 8766`. If the page is already running, open the local link directly. There are no additional Python packages or frontend build steps. The app requires the parent project's dependencies and `models/emotion_ridge_320.joblib`.

## Analyze a recording

Browse or drop a single voice recording. Analysis starts automatically. Use the player to listen and seek. Close the clip or select **Analyze another clip** to start again. The three optional samples play and analyze recordings from the project's CREMA-D dataset. The [dataset license](../data/CREMA-D-LICENSE.txt) applies.

- Supported audio includes WAV, MP3 and FLAC. M4A requires browser decoding support and is converted to mono WAV in memory.
- For reproducible comparisons, use the original WAV or a lossless FLAC. Lossy compression can change the prediction.
- Use mono or stereo speech from 0.25 to 30 seconds, up to 20 MB. Short, clear recordings with one speaker work best.
- The top label is the model prediction. Numeric values are Ridge decision scores. Bars scale the scores relative to the lowest and highest values for this clip. They do not express confidence percentages.
- The server only accepts local requests. It processes audio in memory. No audio file, filename or prediction history is saved by the app. Local Python caches are scoped to `ui/.cache/`.

Run `python ui/test_app.py` in the project environment to compare sample predictions with the Python pipeline and test invalid input.
