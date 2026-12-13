# Ad Click Prediction

Native PyTorch implementations of DeepFM and DLRM for click-through rate prediction.

Install dependencies with python -m pip install -r requirements.txt.
Extract train.csv, valid.csv, and test.csv from [Criteo_x1](https://huggingface.co/datasets/reczoo/Criteo_x1) into data/raw/.
Run the EDA and preprocessing notebooks in order, then run these commands from the repository root:

    python train.py deepfm --epochs 1 --batch-size 2048 --workers 2 --run-name batch2048
    python train.py dlrm --epochs 1 --batch-size 2048 --workers 2 --run-name batch2048
    python evaluate.py checkpoints/deepfm/batch2048/best.pt
    python evaluate.py checkpoints/dlrm/batch2048/best.pt

| Model | Validation log loss | ROC-AUC | Average precision | Accuracy at 0.5 |
|---|---:|---:|---:|---:|
| DeepFM | 0.4462 | 0.8053 | 0.6060 | 79.22% |
| DLRM | 0.4430 | 0.8090 | 0.6130 | 79.42% |
