# Bystander Privacy - Milestone 1 (revised UI)

Open this folder in VS Code (File > Open Folder). `app.py` is the main loop, `detector.py` loads and runs YuNet, and `privacy.py` renders the anonymized output. `requirements.txt` lists dependencies.

## Windows 11 PowerShell

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

The model downloads on first run. Use the **LOCAL PREVIEW** window to click inside the green box around your face. The **PROTECTED OUTPUT** window is the only output intended for sharing. Press R to reset and Q to quit. CSV logs are saved in `logs/`.

## Privacy and research limitations

The local preview contains unprotected faces: never screen-share or record it. The protected output blurs the entire frame and only reveals the selected speaker's central face area; detected bystanders get opaque cartoon overlays. The system uses IoU matching, not identity verification, so a bystander can potentially be revealed if they overlap the selected speaker's box. This prototype is **not** safe for unsupervised high-stakes privacy use. No virtual-camera device is installed. No accuracy claims are made without labeled evaluation data.
