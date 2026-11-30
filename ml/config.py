"""Project-wide settings, kept in one place so every step uses the same values."""

DATA_PATH = "Phising_Training_Dataset.csv"  # the only file used for training and evaluation
CLEANED_PATH = "Phising_Training_Dataset_cleaned.csv"  # output: overwritten on every run, never a new copy
TARGET = "Phishing"                          # label column we create: 1 = phishing, 0 = legitimate

SEED = 42        # fixed randomness -> the same split and the same scores on every run
TEST_SIZE = 0.2  # 20% of the rows are kept aside as the test set
CV_FOLDS = 5     # 5-fold cross-validation

VALID_FEATURE_VALUES = [-1, 0, 1]  # -1 = suspicious, 0 = uncertain, 1 = legitimate-looking
VALID_RESULT_VALUES = [-1, 1]      # in the CSV: -1 = phishing, 1 = legitimate
