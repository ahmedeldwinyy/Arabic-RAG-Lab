# How to put this on GitHub (no command line needed)

You have the folder `arabic-rag-lab`. Everything inside it is the repository.

## 1. Create the repository

1. Open https://github.com/new
2. Repository name: `arabic-rag-lab`
3. Description: `Arabic-first retrieval-augmented QA: Arabic-aware normalisation, chunking, hybrid retrieval, reranking, and a reproducible evaluation`
4. Public. Do **not** tick "Add a README file", "Add .gitignore" or "Choose a license", the folder already has them.
5. Create repository.

## 2. Upload the files

1. On the empty repository page click **uploading an existing file** (or go to `https://github.com/<your-user>/arabic-rag-lab/upload/main`).
2. Drag the **contents** of the `arabic-rag-lab` folder into the browser window, not the folder itself. On macOS press `Cmd+Shift+.` to show hidden files so `.gitignore` goes up too.
   - If your browser refuses to drag folders, drag them one at a time: `README.md`, `LICENSE`, `.gitignore`, `Makefile`, `pyproject.toml`, `requirements*.txt`, `UPLOAD_INSTRUCTIONS.md`, then the folders `src`, `tests`, `scripts`, `configs`, `docs`, `data`, `reports`.
3. Commit message: `Arabic-first RAG pipeline with reproducible evaluation`
4. Click **Commit changes**.

## 3. Check it worked

- The repository home page shows the README with the results table.
- Click into `src/arabic_rag/` and open `pipeline.py`, GitHub renders the code.
- The `artifacts/` folder should **not** be there. It is generated locally and gitignored. If it did upload, delete it: it holds a built index, not source.
- `data/corpus/` should contain 43 `.txt` files plus `manifest.json`.

## 4. Optional: make it look alive

- Add topics on the repository page: `rag`, `arabic-nlp`, `information-retrieval`, `python`, `evaluation`.
- The About box: paste the one-line description above.

## 5. If you prefer the command line later

```bash
cd arabic-rag-lab
git init
git add .
git commit -m "Arabic-first RAG pipeline with reproducible evaluation"
git branch -M main
git remote add origin https://github.com/<your-user>/arabic-rag-lab.git
git push -u origin main
```
