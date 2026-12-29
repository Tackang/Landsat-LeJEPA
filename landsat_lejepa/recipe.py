"""Fixed settings of the published model. They are not command-line options: a checkpoint of this package was
trained with exactly these values, and the product is defined by them."""

# architecture
D = 768                     # encoder width (ViT-Base)
T = 12                      # images per sequence in the two-sensor eras; also the inference cap
N_BANDS = 6                 # blue, green, red, NIR, SWIR1, SWIR2
FEAT_DIM = 128              # dimension of the summarized representation (the product)
PREDICTOR_DROPOUT = 0.1

# data and augmentation
SINGLE_KS = (2, 3, 4, 6)    # sequence lengths of the single-sensor eras (one per batch)
VAR_K_PROB = 0.5            # two-sensor eras: probability of shortening both sequences to K images
VAR_K_MIN = 4               # K ~ U{VAR_K_MIN .. T-1}
SUBPERIOD_PFULL = 0.25      # summarizer input: whole sequence with this probability, else a run of >= SUBPERIOD_MIN images
SUBPERIOD_MIN = 2
RRC_SCALE = (0.3, 1.0)      # random resized crop, area fraction
MIN_SCENES = 30             # patches with fewer valid images are not used for training

# objective
LAMBDA = 0.2                # weight of the SIGReg terms
SIG_KNOTS = 17
SIG_PROJ = 1024
SIG_REF_BATCH = 128         # the SIGReg statistic scales with the global batch; it is rescaled to this reference batch

# optimisation
LR = 1e-4
WEIGHT_DECAY = 1e-3
WARMUP_STEPS = 500
GRAD_CLIP = 1.0
SEED = 3072
