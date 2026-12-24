GitHub Pages cannot run Python (app.py), so `docs/` holds a version that runs all six models in the
visitor's browser. app.py still works locally, unchanged.

1. Unzip this into your project folder, so that `docs` and `make_web_models.py` sit next to `app.py`.
2. In the VS Code terminal, with (.venv) active (stop app.py first with Ctrl+C):

       pip install torch onnx onnxruntime
       python make_web_models.py

   Wait for "6 of 6 models are ready".
3. Test it: `python -m http.server 8000 -d docs`, then open http://localhost:8000 and analyze an image.
4. On GitHub: Add file > Upload files. Drag in the whole `docs` folder, `make_web_models.py`
   and `DEPLOY.md`, then Commit changes.
5. Settings > Pages > Source "Deploy from a branch" > Branch `main`, folder `/docs` > Save.
6. After a few minutes open https://shayon13.github.io/skin-cancer-web/

If you retrain a model, repeat steps 2 and 4.
