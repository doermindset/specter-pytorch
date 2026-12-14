# SPECTER paper search

This branch is part of the project for the **Declarative Programming in Machine Learning** course. It is an app that finds related scientific papers by meaning and explains why each one matched. It uses the SPECTER model we trained previously (training instructions are in the `main` branch).

**Generate the data** (needs the trained model at `checkpoints/vanila_specter/results.ckpt` and a Semantic Scholar key as `SEMANTIC_SCHOLAR_API` in `.env`):

```bash
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu129
aws s3 cp --no-sign-request s3://ai2-s2-research-public/specter/scidocs/paper_metadata_mag_mesh.json data/scidocs/
python eval/save_embeddings.py --checkpoint-path checkpoints/vanila_specter/results.ckpt --output-file data/embeddings/specter.jsonl
python app/build_index.py      # search index
python app/fetch_metadata.py   # authors, citations, domains, open access
python app/evaluate_hnsw.py    # search recall shown in the app
```

**Use the app:** run `python app/app.py`, open <http://127.0.0.1:7860>, type a topic and press **Search**.
