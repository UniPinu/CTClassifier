"""All paths and settings in one place. Every script imports from here."""
from pathlib import Path

ROOT = Path(__file__).parent

# Inputs
ANNOTATIONS = ROOT / "annotations.json"   # Sybil's radiologist boxes (download link in Sybil README)

# Outputs (written inside this folder)
COHORT_DIR = ROOT / "cohort"              # build_cohort.py: patients.csv, scans.csv, control_nodules.csv
PATCH_DIR = ROOT / "patches"              # extract_patches.py: one .npy file per patch + index.csv
TMP_DIR = ROOT / "tmp_dicom"              # extract_patches.py / backtrack.py: the ONE scan currently being processed
CHECK_DIR = ROOT / "checks"               # training curves and evaluation summaries
MODEL_DIR = ROOT / "models"               # train_cnn.py / gru.py: trained weights + training log
TRACK_DIR = ROOT / "tracks"               # backtrack.py: one cube per lesion per screening + tracks.csv
CNN_MODEL = MODEL_DIR / "cnn_final.pt"    # the frozen CNN (never overwritten by training)

# Budget
MAX_GB = 50                               # never use more disk than this

# Cohort
CONTROLS_PER_CASE = 3
SEED = 42

# Patches
STORE = 72        # stored cube size in voxels (1 voxel = 1 mm) ...
PATCH = 64        # ... the network sees 64^3, so training can shift the crop by up to +-4 mm
N_RANDOM = 1      # random lung patches ("easy negatives") per scan

# Training
BATCH_SIZE = 32
EPOCHS = 120      # as the final CNN
LEARNING_RATE = 1e-3

# Backtracking (backtrack.py) and the GRU tracker (embed.py, gru.py, ablation.py)
TEMPLATE = 48         # mm cube of anatomy around the lesion that is searched for in the earlier scan
SEARCH = 20           # mm the match may move from the first guess, in every direction
SNAP_MM = 15          # a known lesion this close to the match is taken as the same lesion
N_AUG = 8             # augmented embeddings per cube, for training the tracker
TRACKER_EPOCHS = 300  # gru.py: the epoch with the best validation AUC is kept
TRACKER_LR = 1e-3
TRACKER_BATCH = 64
ABLATION_EPOCHS = 50  # ablation.py: fixed, the weights after the last epoch are used
ABLATION_SEEDS = 5    # ablation.py: seeds 42-46, scores averaged
N_BOOTSTRAP = 2000    # resamples of whole patients for every 95% confidence interval

