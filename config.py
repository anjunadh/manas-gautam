def display(obj):
    print(obj.to_string() if hasattr(obj, "to_string") else obj)
import os, gc, time, json, random, hashlib, warnings
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
import imagehash
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers as L
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
    balanced_accuracy_score, matthews_corrcoef, roc_auc_score, average_precision_score,
    confusion_matrix, classification_report, roc_curve, precision_recall_curve,
    brier_score_loss, log_loss)
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from scipy.ndimage import binary_erosion, distance_transform_edt
from scipy.stats import t
SEED=42
QUICK_RUN=os.getenv("QUICK_RUN", "0")=="1"
RUN_QU_EX=os.getenv("RUN_QU_EX", "1")=="1"
RUN_EXTERNAL=os.getenv("RUN_EXTERNAL", "0")=="1"  # frozen primary fold 1 pipeline; no external tuning
RUN_RANDOM_BASELINE=os.getenv("RUN_RANDOM_BASELINE", "0")=="1"  # optional equal-budget control
JOINT_SEGMENTATION=os.getenv("JOINT_SEGMENTATION", "0")=="1"  # optional four-objective search, separate from fixed U-Net protocol
FINE_TUNE=os.getenv("FINE_TUNE", "0")=="1"
SIZE=224
FOLDS=5
TRIALS=6 if QUICK_RUN else 30
CAND_EPOCHS=2 if QUICK_RUN else 12
FINAL_EPOCHS=3 if QUICK_RUN else 50
SEG_EPOCHS=2 if QUICK_RUN else 50
SEG_BATCH=8
PATIENCE=5
FAIL_DICE=0.70  # explicit implementation convention, not specified by manuscript
ROOT=Path(os.getenv('OUTPUT_DIR', str(Path(__file__).resolve().parents[1]/'runs'))); ROOT.mkdir(parents=True,exist_ok=True)
LOCAL_ROOTS={'radiography':os.getenv('RADIOGRAPHY_ROOT'),'qu_ex':os.getenv('QU_EX_ROOT')}  # optionally supply extracted Kaggle paths
PATIENT_MANIFEST=os.getenv("PATIENT_MANIFEST")  # CSV: image (absolute path), patient_id (globally harmonized), optional source_group
keras.utils.set_random_seed(SEED)
for gpu in tf.config.list_physical_devices('GPU'):
    try: tf.config.experimental.set_memory_growth(gpu,True)
    except RuntimeError: pass
print('TensorFlow:',tf.__version__, 'GPUs:',tf.config.list_physical_devices('GPU'))
